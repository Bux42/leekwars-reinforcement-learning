"""Policy and value network.

Most inputs and nearly all actions are zeros. The map and the legal actions are therefore
lists of indices.

The map has a fixed shape: the cells outside it only depend on where the acting entity
stands. The network gets that position, and only the cells that hold something.
"""

import copy

import torch
from torch import nn

from .vec import action_table

MAP_CELLS = 2381
MAP_RADIUS = 34
CATEGORIES = 8
FREE = 1
HELD = CATEGORIES - FREE - 1        # categories of the cells that hold something
PLACES = 35 ** 2                    # where the map can be

# Entity blocks in the floats: see specs/Observation.md.
ENTITY_START, ENTITY_SIZE, ENTITIES = 3, 116, 18
PRESENT, DX, DY = 0, 18, 19


def relative_cells():
    """dx and dy of each cell of the map observation."""
    rows = [(x, y) for y in range(-MAP_RADIUS, MAP_RADIUS + 1)
            for x in range(abs(y) - MAP_RADIUS, MAP_RADIUS - abs(y) + 1)]
    return torch.tensor(rows, dtype=torch.float32).unbind(1)


def map_index(dx, dy):
    """Position of relative cells in the map, for integer tensors."""
    radius = MAP_RADIUS
    above = (dy + radius) ** 2
    below = MAP_CELLS - (radius - dy + 1) ** 2
    return torch.where(dy <= 0, above, below) + dx + radius - dy.abs()


def gather(values, offsets, counts, picked, sizes):
    """The lists of some rows, from the lists of all rows, one after the other.

    offsets and counts tell where the list of each row is. sizes is counts[picked], on the
    CPU. Returns the lists, and for each of their values the row it comes from.
    """
    total = int(sizes.sum())
    chosen = counts[picked]
    rows = torch.repeat_interleave(torch.arange(len(picked), device=values.device), chosen,
                                   output_size=total)
    starts = chosen.cumsum(0) - chosen
    where = torch.arange(total, device=values.device) + (offsets[picked] - starts)[rows]
    return values[where], rows


def action_tools(kind, item):
    """What each action uses: 0 ends the turn, 1 moves, then the weapons, the chips, and
    equipping each weapon. Weapons and chips are counted over all actions."""
    table = torch.from_numpy(action_table()).long()
    weapons = int(table[table[:, 0] == 2, 1].max()) + 1
    chips = int(table[table[:, 0] == 3, 1].max()) + 1
    return torch.where(kind == 2, 2 + item, torch.where(
        kind == 3, 2 + weapons + item, torch.where(kind == 4, 2 + weapons + chips + item,
                                                   kind)))


class Legal:
    """The legal actions of a batch, as flat lists of (row, action) pairs, by row."""

    def __init__(self, actions, sizes, rows=None):
        """sizes are the numbers of legal actions, on the CPU."""
        device = actions.device
        self.batch = len(sizes)
        self.actions = actions.long()
        self.sizes = sizes.long()
        self.starts = self.sizes.cumsum(0) - self.sizes
        self.offsets = self.starts.to(device, non_blocking=True)
        if rows is None:
            rows = torch.repeat_interleave(torch.arange(self.batch, device=device),
                                           self.sizes.to(device, non_blocking=True),
                                           output_size=len(actions))
        self.rows = rows


class Inputs:
    """What the network receives for a batch of decisions."""

    def __init__(self, floats, place, held, held_sizes, legal, held_rows=None, sight=None,
                 sight_sizes=None):
        """held holds a code per cell that is not free, held_sizes their numbers, on the CPU.
        sight, if given, the cells from which the enemy leek is seen, and their numbers."""
        self.floats = floats
        self.place = place.long()
        self.held = held.long()
        self.held_sizes = held_sizes.long()
        self.held_offsets = (self.held_sizes.cumsum(0) - self.held_sizes).to(
            floats.device, non_blocking=True)
        if held_rows is None:
            # Where the sizes are, so that the network never waits for them.
            held_rows = torch.repeat_interleave(torch.arange(len(self.held_sizes)),
                                                self.held_sizes).to(floats.device)
        self.held_rows = held_rows
        self.legal = legal
        self.sight = None if sight is None else sight.long()
        if sight is not None:
            sight_sizes = sight_sizes.long()
            self.sight_offsets = (sight_sizes.cumsum(0) - sight_sizes).to(floats.device,
                                                                          non_blocking=True)
            self.sight_rows = torch.repeat_interleave(
                torch.arange(len(sight_sizes), device=sight_sizes.device),
                sight_sizes).to(floats.device)

    def cells(self):
        """Category of each cell. Those outside the map are said to be free."""
        device, batch = self.floats.device, len(self.floats)
        cells = torch.full((batch, MAP_CELLS), FREE, device=device)
        cells[self.held_rows, self.held // HELD] = self.held % HELD + FREE + 1
        return cells


class Distribution:
    """Probabilities over the legal actions of each row, from their flat logits."""

    def __init__(self, logits, legal):
        self.legal = legal
        rows, batch = legal.rows, legal.batch
        largest = torch.full((batch,), -torch.inf, dtype=logits.dtype, device=logits.device)
        largest = largest.scatter_reduce(0, rows, logits.detach(), "amax")
        shifted = logits - largest[rows]
        total = logits.new_zeros(batch).index_add(0, rows, shifted.exp())
        self.log_probs = shifted - total.log()[rows]
        self.probs = self.log_probs.exp()

    def entropy(self):
        zeros = self.log_probs.new_zeros(self.legal.batch)
        return -zeros.index_add(0, self.legal.rows, self.probs * self.log_probs)

    def sample(self, generator=None):
        """Positions in the flat lists, one per row, on the CPU."""
        # There: short lists, and floating-point cumsum is not deterministic on GPU.
        legal = self.legal
        cumulated = self.probs.detach().cpu().double().cumsum(0)
        ends = cumulated[legal.starts + legal.sizes - 1]
        starts = torch.cat([ends.new_zeros(1), ends[:-1]])
        uniform = torch.rand(legal.batch, dtype=torch.float64, generator=generator)
        position = torch.searchsorted(cumulated, starts + uniform * (ends - starts),
                                      right=True)
        # Rounding must never leave the row.
        return torch.minimum(torch.maximum(position, legal.starts),
                             legal.starts + legal.sizes - 1)

    def best(self):
        """Positions of the likeliest actions, the first one on ties, on the CPU."""
        legal = self.legal
        largest = torch.full((legal.batch,), -torch.inf, dtype=self.log_probs.dtype,
                             device=self.log_probs.device)
        largest = largest.scatter_reduce(0, legal.rows, self.log_probs, "amax")
        candidates = (self.log_probs == largest[legal.rows]).nonzero(as_tuple=True)[0]
        rows = legal.rows[candidates]
        first = torch.ones_like(rows, dtype=torch.bool)
        first[1:] = rows[1:] != rows[:-1]
        return candidates[first].cpu()


class FlatHead(nn.Module):
    """One independent output per action."""

    def __init__(self, hidden, actions):
        super().__init__()
        self.logits = nn.Linear(hidden, actions)
        # Nearly uniform at first.
        nn.init.normal_(self.logits.weight, std=0.001)
        nn.init.zeros_(self.logits.bias)

    def forward(self, hidden, inputs):
        # Every output is computed: gathering the weights of the legal ones only is no
        # faster, and takes far more memory.
        legal = inputs.legal
        return self.logits(hidden)[legal.rows, legal.actions]


class PairHead(nn.Module):
    """Scores an action from what it uses (item, move, end of turn) and its target cell.

    What is learned about a cell (its category, its place, the entity on it) serves every
    item, and what is learned about an item serves every cell.
    """

    def __init__(self, hidden, actions, size=32):
        super().__init__()
        table = torch.from_numpy(action_table()[:actions]).long()
        kind, item, dx, dy = table.unbind(1)
        tool = action_tools(kind, item)
        self.register_buffer("tool", tool, persistent=False)
        self.register_buffer("cell", map_index(dx, dy), persistent=False)
        x, y = relative_cells()
        x, y = x / 10, y / 10
        places = torch.stack([x, y, x * x, y * y, x * y, x.abs() + y.abs()], 1)
        self.register_buffer("places", places, persistent=False)
        tools = int(tool.max()) + 1
        self.category = nn.Embedding(CATEGORIES, size)
        self.place = nn.Embedding(MAP_CELLS, size)
        self.geometry = nn.Linear(places.shape[1], size, bias=False)
        self.entity = nn.Linear(ENTITY_SIZE, size)
        self.fixed = nn.Embedding(tools, size)      # what the tool looks for, always
        self.adapted = nn.Embedding(tools, size)    # weighted by the situation
        self.weights = nn.Linear(hidden, size)
        self.shared = nn.Linear(hidden, size)       # what the situation looks for
        self.preference = nn.Linear(hidden, tools)  # of the tool, whatever the cell
        for module in (self.category, self.fixed, self.adapted):
            nn.init.normal_(module.weight, std=0.1)
        nn.init.normal_(self.place.weight, std=0.01)
        for module in (self.weights, self.shared, self.preference):
            nn.init.orthogonal_(module.weight, gain=0.1)
            nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.entity.weight, gain=0.1)
        nn.init.zeros_(self.entity.bias)
        nn.init.normal_(self.geometry.weight, std=0.1)

    def forward(self, hidden, inputs):
        legal = inputs.legal
        rows, tool, cell = legal.rows, self.tool[legal.actions], self.cell[legal.actions]
        batch = hidden.shape[0]
        blocks = inputs.floats[:, ENTITY_START:ENTITY_START + ENTITIES * ENTITY_SIZE]
        blocks = blocks.reshape(batch, ENTITIES, ENTITY_SIZE)
        present = blocks[:, :, PRESENT] > 0
        entities = self.entity(blocks)
        entities = torch.cat([entities.new_zeros(batch, 1, entities.shape[2]), entities], 1)
        where = map_index((blocks[:, :, DX] * MAP_RADIUS).round().long(),
                          (blocks[:, :, DY] * MAP_RADIUS).round().long())
        holder = torch.zeros(batch, MAP_CELLS, dtype=torch.long, device=hidden.device)
        row, slot = present.nonzero(as_tuple=True)
        holder[row, where[row, slot]] = slot + 1
        target = (self.category(inputs.cells()[rows, cell])
                  + self.place(cell) + self.geometry(self.places)[cell]
                  + entities[rows, holder[rows, cell]])
        wanted = (self.fixed(tool) + self.adapted(tool) * self.weights(hidden)[rows]
                  + self.shared(hidden)[rows])
        return (wanted * target).sum(1) + self.preference(hidden)[rows, tool]


def entity_holders(floats):
    """Entity blocks, and for each cell of the map the entity on it: its slot + 1, or 0."""
    batch = floats.shape[0]
    blocks = floats[:, ENTITY_START:ENTITY_START + ENTITIES * ENTITY_SIZE]
    blocks = blocks.reshape(batch, ENTITIES, ENTITY_SIZE)
    present = blocks[:, :, PRESENT] > 0
    where = map_index((blocks[:, :, DX] * MAP_RADIUS).round().long(),
                      (blocks[:, :, DY] * MAP_RADIUS).round().long())
    # Absent entities go to an extra cell, dropped: no nonzero(), which waits for the GPU.
    where = torch.where(present, where, MAP_CELLS)
    slots = torch.arange(1, ENTITIES + 1, device=floats.device).expand(batch, ENTITIES)
    holder = torch.zeros(batch, MAP_CELLS + 1, dtype=torch.long, device=floats.device)
    holder.scatter_(1, where, slots)
    return blocks, holder[:, :MAP_CELLS]


GRID = 35                           # every map fits around its center: |x| + |y| <= 17
GRID_CHANNELS = HELD + 2            # what holds each cell, sight, inside the map


class MapGrid(nn.Module):
    """The map as an image around its center, turned like the rest: a channel per kind of
    cell that holds something, one for the cells from which the enemy leek can be seen, one
    for the inside of the map. Convolutions, the first one halving the size. Gives a summary
    of the whole map, and what the network sees around each cell."""

    def __init__(self, branch, channels=32, layers=3):
        super().__init__()
        dx, dy = relative_cells()
        self.register_buffer("cell_x", dx.long(), persistent=False)
        self.register_buffer("cell_y", dy.long(), persistent=False)
        side = torch.arange(GRID) - GRID // 2
        inside = (side.abs()[None, :] + side.abs()[:, None] <= GRID // 2).float()
        self.register_buffer("inside", inside, persistent=False)
        convolutions = [nn.Conv2d(GRID_CHANNELS, channels, 3, padding=1, stride=2), nn.ReLU()]
        for _ in range(layers - 1):
            convolutions += [nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU()]
        self.convolutions = nn.Sequential(*convolutions)
        self.summary = nn.Linear(2 * channels, branch)
        self.channels = channels

    def where(self, cell, rows, inputs):
        """Position in the grid of cells of the map observation, for some rows: flat index,
        and whether it is in the grid."""
        place = inputs.place.index_select(0, rows)
        x = self.cell_x[cell] - (place % 35 - 17) + GRID // 2
        y = self.cell_y[cell] - (place // 35 - 17) + GRID // 2
        inside = (x >= 0) & (x < GRID) & (y >= 0) & (y < GRID)
        return y.clamp(0, GRID - 1) * GRID + x.clamp(0, GRID - 1), inside

    def forward(self, inputs):
        batch, device = len(inputs.floats), inputs.floats.device
        # Built where and as the convolutions read it: channels last, in bfloat16 on GPU.
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        image = torch.zeros(batch, GRID, GRID, GRID_CHANNELS, dtype=dtype, device=device)
        image[:, :, :, GRID_CHANNELS - 1] = self.inside
        image = image.view(-1)
        lists = [(inputs.held // HELD, inputs.held_rows, inputs.held % HELD)]
        if inputs.sight is not None:
            lists.append((inputs.sight, inputs.sight_rows,
                          torch.full_like(inputs.sight, HELD)))
        for cell, rows, channel in lists:
            flat, inside = self.where(cell, rows, inputs)
            index = (rows * (GRID * GRID) + flat) * GRID_CHANNELS + channel
            image.index_fill_(0, index[inside], 1)
        image = image.view(batch, GRID, GRID, GRID_CHANNELS).permute(0, 3, 1, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            seen = self.convolutions(image)
        pooled = torch.cat([seen.mean((2, 3)), seen.amax((2, 3))], 1).float()
        return self.summary(pooled), seen

    def around(self, seen, cell, rows, inputs):
        """What the network sees around cells, for some rows."""
        flat, _ = self.where(cell, rows, inputs)
        y, x = flat // GRID // 2, flat % GRID // 2
        side = seen.shape[2]
        # Channels last: a view.
        seen = seen.permute(0, 2, 3, 1).reshape(-1, self.channels)
        return seen.index_select(0, (rows * side + y) * side + x).float()


# Items of each leek in the floats: see specs/Observation.md.
ITEMS_START = ENTITY_START + ENTITIES * ENTITY_SIZE
ITEMS_SIZE = 284


class ItemEncoder(nn.Module):
    """A vector per item of the action space, from its description in the game data (see
    items.py): its properties, and the sum of a vector per effect, from the effect's type
    and numbers. What is learned about an effect serves every item that has it."""

    def __init__(self, size=64):
        super().__init__()
        from .items import EFFECT_IDS, STATIC, VALUES, describe_items
        statics, ids, values = describe_items()
        self.register_buffer("statics", torch.from_numpy(statics), persistent=False)
        self.register_buffer("ids", torch.from_numpy(ids), persistent=False)
        self.register_buffer("values", torch.from_numpy(values), persistent=False)
        self.weapons = int(statics[:, 0].sum())
        self.count = len(statics)
        self.size = size
        self.static = nn.Linear(STATIC, size)
        self.effect = nn.Embedding(EFFECT_IDS, size)
        self.numbers = nn.Linear(VALUES, size)
        self.effect_out = nn.Linear(size, size)
        self.out = nn.Linear(size, size)
        nn.init.normal_(self.effect.weight, std=0.1)

    def forward(self):
        present = (self.ids > 0).unsqueeze(2).to(self.values.dtype)
        effects = self.effect_out(torch.relu(self.effect(self.ids) + self.numbers(self.values)))
        return self.out(torch.relu(self.static(self.statics) + (effects * present).sum(1)))


class TargetHead(nn.Module):
    """Scores each legal action with a small network that sees, side by side, the situation
    and the action: its tool (end of turn, move, weapon or chip) and what is known about its
    target cell, its category and place, the entity on it, and whether the enemy leek can be
    seen from it. What is learned about targets serves every tool. A bias per action keeps
    what is particular to each one.
    """

    def __init__(self, hidden, actions, size=64, width=128, grid_channels=0, item_size=0):
        super().__init__()
        table = torch.from_numpy(action_table()[:actions]).long()
        kind, item, dx, dy = table.unbind(1)
        tool = action_tools(kind, item)
        self.register_buffer("tool", tool, persistent=False)
        self.register_buffer("cell", map_index(dx, dy), persistent=False)
        self.situation = nn.Linear(hidden, size)
        self.tools = nn.Embedding(int(tool.max()) + 1, size)
        self.category = nn.Embedding(CATEGORIES, size)
        self.place = nn.Embedding(MAP_CELLS, size)
        self.entity = nn.Linear(ENTITY_SIZE, size)
        self.seen = nn.Embedding(2, size)
        self.surroundings = nn.Linear(grid_channels, size) if grid_channels else None
        # What the item of a weapon or chip does, added to its tool's own vector.
        self.described = nn.Linear(item_size, size) if item_size else None
        self.score = nn.Sequential(nn.ReLU(), nn.Linear(2 * size, width), nn.ReLU(),
                                   nn.Linear(width, 1))
        self.bias = nn.Embedding(len(table), 1)
        for module in (self.tools, self.category, self.place, self.seen):
            nn.init.normal_(module.weight, std=0.1)
        nn.init.zeros_(self.bias.weight)
        # Nearly uniform at first.
        nn.init.normal_(self.score[-1].weight, std=0.001)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, hidden, inputs, grid=None, described=None):
        """described: what each tool's item does, as Policy.item_tables gives it."""
        # index_select everywhere: its gradient adds rows, where indexing and embeddings sort
        # their many indices, which is much slower.
        legal = inputs.legal
        rows, cell = legal.rows, self.cell[legal.actions]
        batch, size = len(hidden), self.tools.weight.shape[1]
        blocks, holder = entity_holders(inputs.floats)
        entities = torch.cat([hidden.new_zeros(batch, 1, size), self.entity(blocks)], 1)
        on_cell = rows * MAP_CELLS + cell
        # What each action is, whatever the situation: its tool and its target's place.
        tools = self.tools.weight
        if described is not None:
            tools = tools + described
        actions = (tools.index_select(0, self.tool)
                   + self.place.weight.index_select(0, self.cell))
        # Tiny tables: a product with one-hot rows, faster than adding into them at once.
        category = nn.functional.one_hot(inputs.cells().reshape(-1).index_select(0, on_cell),
                                         CATEGORIES).to(hidden.dtype)
        target = (actions.index_select(0, legal.actions) + category @ self.category.weight
                  + entities.reshape(-1, size).index_select(
                      0, rows * (ENTITIES + 1) + holder.reshape(-1).index_select(0, on_cell)))
        if inputs.sight is not None:
            seen = torch.zeros(batch * MAP_CELLS, dtype=torch.long, device=hidden.device)
            seen.index_fill_(0, inputs.sight_rows * MAP_CELLS + inputs.sight, 1)
            seen = nn.functional.one_hot(seen.index_select(0, on_cell), 2).to(hidden.dtype)
            target = target + seen @ self.seen.weight
        if self.surroundings is not None:
            module, seen = grid
            target = target + self.surroundings(module.around(seen, cell, rows, inputs))
        both = torch.cat([self.situation(hidden).index_select(0, rows), target], 1)
        return (self.score(both).squeeze(1)
                + self.bias.weight.squeeze(1).index_select(0, legal.actions))


class Policy(nn.Module):
    def __init__(self, actions, floats, branch=128, hidden=256, mask_input=True,
                 head="flat", layers=2, sight=False, entities="flat", map="sum",
                 grid_channels=32, grid_layers=3, items="names", value_bins=0,
                 value_low=-2.0, value_high=2.0):
        """value_bins: 0 for a value of one number, else a distribution over that many values
        evenly spread from value_low to value_high (HL-Gauss, see ppo.hl_gauss_loss): the
        value is its mean."""
        super().__init__()
        self.settings = {"actions": actions, "floats": floats, "branch": branch,
                         "hidden": hidden, "mask_input": mask_input, "head": head,
                         "layers": layers, "sight": sight, "entities": entities, "map": map,
                         "grid_channels": grid_channels, "grid_layers": grid_layers,
                         "items": items, "value_bins": value_bins, "value_low": value_low,
                         "value_high": value_high}
        # A vector per (cell, category) for obstacles and entities, and one per position
        # on the map: together they say as much as the whole map.
        self.map = nn.EmbeddingBag(MAP_CELLS * HELD, branch, mode="sum")
        self.position = nn.Embedding(PLACES, branch)
        # A vector per cell from which the enemy leek can be seen.
        self.sight = nn.EmbeddingBag(MAP_CELLS, branch, mode="sum") if sight else None
        if entities == "flat":
            self.floats = nn.Linear(floats, branch)
            self.entity = None
        elif entities == "set":
            # The same network for every entity, plus a vector per slot of the turn order:
            # summed over the entities present, and the acting one's (slot 0) apart.
            self.floats = nn.Linear(floats - ENTITIES * ENTITY_SIZE, branch)
            self.entity = nn.Linear(ENTITY_SIZE, branch)
            self.slot = nn.Parameter(torch.randn(ENTITIES, branch) * 0.1)
            self.entity_out = nn.Linear(branch, branch)
        else:
            raise ValueError(f"unknown entities {entities!r}")
        # A vector per action, summed over the legal ones.
        self.mask = nn.EmbeddingBag(actions, branch, mode="sum") if mask_input else None
        if map == "grid":
            self.grid = MapGrid(branch, grid_channels, grid_layers)
        elif map == "sum":
            self.grid = None
        else:
            raise ValueError(f"unknown map {map!r}")
        if items == "described":
            # Each leek's equipment from what its items do: equipped, on cooldown, in hand.
            self.items = ItemEncoder()
            self.equipped = nn.Linear(self.items.size, branch, bias=False)
            self.cooling = nn.Linear(self.items.size, branch, bias=False)
            self.holding = nn.Linear(self.items.size, branch, bias=False)
            self.equipment = nn.Linear(branch, branch)
        elif items == "names":
            self.items = None
        else:
            raise ValueError(f"unknown items {items!r}")
        width = branch * ((3 if mask_input else 2) + (2 if entities == "set" else 0)
                          + (1 if map == "grid" else 0) + (2 if items == "described" else 0))
        trunk = [nn.LayerNorm(width), nn.ReLU()]
        for i in range(layers):
            trunk += [nn.Linear(hidden if i else width, hidden), nn.ReLU()]
        self.trunk = nn.Sequential(*trunk)
        if head == "flat":
            self.policy = FlatHead(hidden, actions)
        elif head == "pair":
            self.policy = PairHead(hidden, actions)
        elif head == "target":
            self.policy = TargetHead(hidden, actions,
                                     grid_channels=self.grid.channels if self.grid else 0,
                                     item_size=self.items.size if self.items else 0)
        else:
            raise ValueError(f"unknown head {head!r}")
        self.value = nn.Linear(hidden, value_bins or 1)
        if value_bins:
            self.register_buffer("value_support",
                                 torch.linspace(value_low, value_high, value_bins),
                                 persistent=False)
        # A network made before some actions existed (they come last) never takes them.
        self.partial = actions < len(action_table())
        nn.init.normal_(self.map.weight, std=0.1)
        nn.init.normal_(self.position.weight, std=0.1)
        if sight:
            nn.init.normal_(self.sight.weight, std=0.1)
        if mask_input:
            nn.init.normal_(self.mask.weight, std=0.06)
        nn.init.orthogonal_(self.value.weight, gain=1)
        nn.init.zeros_(self.value.bias)

    def _trunk(self, inputs):
        where = self.map(inputs.held, inputs.held_offsets) + self.position(inputs.place)
        if self.sight is not None:
            if inputs.sight is None:
                raise ValueError("this network needs the sight lists")
            where = where + self.sight(inputs.sight, inputs.sight_offsets)
        if self.entity is None:
            parts = [where, self.floats(inputs.floats)]
        else:
            end = ENTITY_START + ENTITIES * ENTITY_SIZE
            floats = inputs.floats
            blocks = floats[:, ENTITY_START:end].reshape(len(floats), ENTITIES, ENTITY_SIZE)
            present = (blocks[:, :, PRESENT] > 0).to(floats.dtype).unsqueeze(2)
            encoded = self.entity_out(torch.relu(self.entity(blocks) + self.slot)) * present
            rest = torch.cat([floats[:, :ENTITY_START], floats[:, end:]], 1)
            parts = [where, self.floats(rest), encoded.sum(1), encoded[:, 0]]
        if self.mask is not None:
            unknown = getattr(inputs, "unknown", None)
            parts.append(self.mask(inputs.legal.actions, inputs.legal.offsets,
                                   per_sample_weights=None if unknown is None else
                                   (~unknown).to(self.mask.weight.dtype)))
        grid = tables = None
        if self.grid is not None:
            summary, seen = self.grid(inputs)
            parts.append(summary)
            grid = (self.grid, seen)
        if self.items is not None:
            tables = self.item_tables()
            parts += self.equipment_of(inputs.floats, tables[0])
        return self.trunk(torch.cat(parts, 1)), (grid, tables)

    def item_tables(self):
        """What depends on the items only: how each part of a leek's item block counts in
        its equipment (ITEMS_SIZE x branch), and what each tool's item does for the target
        head, or None. Without gradients, kept while the weights stay the same."""
        modules = [self.items, self.equipped, self.cooling, self.holding]
        described = getattr(self.policy, "described", None)
        if described is not None:
            modules.append(described)
        grad = torch.is_grad_enabled()
        if not grad:
            key = tuple((p.data_ptr(), p._version) for m in modules for p in m.parameters())
            if getattr(self, "_tables_key", None) == key:
                return self._tables
        items = self.items()
        weapons = self.items.weapons
        # A leek's block: equipped (every item), chip cooldowns, then weapon in hand.
        equipment = torch.cat([self.equipped(items), self.cooling(items)[weapons:],
                               self.holding(items)[:weapons]])
        tools = None
        if described is not None:
            # End of turn and moves, weapons and chips, equipping each weapon.
            projected = described(items)
            tools = torch.cat([projected.new_zeros(2, projected.shape[1]), projected,
                               projected[:weapons]])[:self.policy.tools.num_embeddings]
        tables = (equipment, tools)
        if not grad:
            self._tables_key, self._tables = key, tables
        return tables

    def equipment_of(self, floats, equipment):
        """Each leek's equipment, the acting team's then the enemy's: sums over its items of
        what they do, as equipped, on cooldown and in hand, both leeks at once."""
        blocks = floats[:, ITEMS_START:ITEMS_START + 2 * ITEMS_SIZE].reshape(
            len(floats), 2, ITEMS_SIZE)
        both = self.equipment(torch.relu(blocks @ equipment))
        return [both[:, 0], both[:, 1]]

    def forward(self, inputs, value_logits=False):
        """Returns distribution and value, and with value_logits those of the value's
        distribution (None for a value of one number)."""
        legal, unknown = inputs.legal, None
        if self.partial:
            # Actions this network does not know: as if they were not legal.
            unknown = legal.actions >= self.settings["actions"]
            inputs = copy.copy(inputs)
            inputs.legal = copy.copy(legal)
            inputs.legal.actions = legal.actions.masked_fill(unknown, 0)
            inputs.unknown = unknown
        hidden, (grid, tables) = self._trunk(inputs)
        if isinstance(self.policy, TargetHead):
            logits = self.policy(hidden, inputs, grid, tables[1] if tables else None)
        else:
            logits = self.policy(hidden, inputs)
        if unknown is not None:
            logits = logits.masked_fill(unknown, -1e9)
        out = self.value(hidden)
        if self.settings["value_bins"]:
            value = (torch.softmax(out.float(), 1) * self.value_support).sum(1)
            bins = out
        else:
            value, bins = out.squeeze(1), None
        if value_logits:
            return Distribution(logits, legal), value, bins
        return Distribution(logits, legal), value
