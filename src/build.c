#include "leekrl/build.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lw_chip.h"
#include "lw_constants.h"
#include "lw_weapon.h"

/* From `from` points bought, `capital` buys `gain` points. The last step of a
 * stat has no upper bound. Mirrors COSTS in the game client's costs.ts. */
typedef struct {
    int from;
    int capital;
    int gain;
} cost_step;

#define MAX_STEPS 15

static const struct {
    int count;
    cost_step steps[MAX_STEPS];
} costs[LEEKRL_STAT_COUNT] = {
#define MAIN_STAT {4, {{0, 1, 2}, {200, 1, 1}, {400, 2, 1}, {600, 3, 1}}}
#define CORE_STAT {9, {{0, 20, 1}, {1, 30, 1}, {2, 40, 1}, {3, 50, 1}, {4, 60, 1}, \
                       {5, 70, 1}, {6, 80, 1}, {7, 90, 1}, {8, 100, 1}}}
    {3, {{0, 1, 4}, {1000, 1, 3}, {2000, 1, 2}}}, /* life */
    MAIN_STAT,                                    /* strength */
    MAIN_STAT,                                    /* wisdom */
    MAIN_STAT,                                    /* agility */
    MAIN_STAT,                                    /* resistance */
    MAIN_STAT,                                    /* science */
    MAIN_STAT,                                    /* magic */
    {1, {{0, 1, 1}}},                             /* frequency */
    CORE_STAT,                                    /* cores */
    CORE_STAT,                                    /* ram */
    {15, {{0, 30, 1}, {1, 35, 1}, {2, 40, 1}, {3, 45, 1}, {4, 50, 1}, {5, 55, 1},
          {6, 60, 1}, {7, 65, 1}, {8, 70, 1}, {9, 75, 1}, {10, 80, 1}, {11, 85, 1},
          {12, 90, 1}, {13, 95, 1}, {14, 100, 1}}}, /* tp */
    {9, {{0, 20, 1}, {1, 40, 1}, {2, 60, 1}, {3, 80, 1}, {4, 100, 1}, {5, 120, 1},
         {6, 140, 1}, {7, 160, 1}, {8, 180, 1}}}    /* mp */
#undef MAIN_STAT
#undef CORE_STAT
};

/* Level 301, before capital and components. */
static const int base_stats[LEEKRL_STAT_COUNT] = {
    1000, 0, 0, 0, 0, 0, 0, 100, 1, 6, 10, 3
};

/* Never drawn: legacy components, and rgb which only gives 1 life. */
static const char *const undrawn[] = {"recovery_core", "recovery_ram", "rgb"};

/* Draws are made among at most this many weapons, or components. */
#define MAX_CHOICES 256

/* What semi-random builds know of an item. */
typedef struct {
    double use[LEEKRL_STAT_COUNT]; /* TP cost, split among what its effects scale with */
    int relies[LEEKRL_STAT_COUNT]; /* what its effects scale with, or depend on */
    int cost;
    int level;                     /* weapons only */
    int legendary;
} item_profile;

struct leekrl_build_pool {
    int *weapons;
    int *chips;
    int n_weapons;
    int n_chips;
    item_profile *weapon_profiles;
    item_profile *chip_profiles;
    double mean_cost;              /* of all weapons and chips */
    size_t n_components;
    unsigned char *drawable;       /* by position in leekrl_components */
    /* [(ignored * n_components + a) * n_components + b]: a dominates b, both drawable,
     * when the item-only stats of the bits of ignored count for nothing. */
    unsigned char *dominates;
};

/* Characteristics that only items make useful. */
#define ITEM_ONLY 5
static const int item_only_stats[ITEM_ONLY] = {
    LEEKRL_STAT_STRENGTH, LEEKRL_STAT_WISDOM, LEEKRL_STAT_RESISTANCE, LEEKRL_STAT_SCIENCE,
    LEEKRL_STAT_MAGIC
};

static const cost_step *next_step(int stat, int bought)
{
    int i = costs[stat].count - 1;
    while (i > 0 && costs[stat].steps[i].from > bought) --i;
    return &costs[stat].steps[i];
}

int leekrl_build_base(leekrl_stat stat)
{
    return (int)stat >= 0 && stat < LEEKRL_STAT_COUNT ? base_stats[stat] : 0;
}

int leekrl_build_cost(leekrl_stat stat, int bought)
{
    int total = 0, points = 0;
    if ((int)stat < 0 || stat >= LEEKRL_STAT_COUNT || bought < 0) return -1;
    while (points < bought) {
        const cost_step *step = next_step(stat, points);
        points += step->gain;
        total += step->capital;
        if (total > LEEKRL_BUILD_CAPITAL) return -1;
    }
    return points == bought ? total : -1;
}

int leekrl_build_points(leekrl_stat stat, int capital)
{
    int total = 0, points = 0;
    if ((int)stat < 0 || stat >= LEEKRL_STAT_COUNT || capital < 0) return -1;
    while (total < capital) {
        const cost_step *step = next_step(stat, points);
        points += step->gain;
        total += step->capital;
    }
    return total == capital ? points : -1;
}

static const leekrl_component *find_component(int id)
{
    size_t i, n;
    const leekrl_component *list = leekrl_components(&n);
    for (i = 0; i < n; ++i)
        if (list[i].id == id) return &list[i];
    return NULL;
}

int leekrl_build_stat(const leekrl_build *build, leekrl_stat stat)
{
    int i, value = base_stats[stat] + build->bought[stat] + build->altered[stat];
    for (i = 0; i < LEEKRL_BUILD_COMPONENTS; ++i) {
        const leekrl_component *component = find_component(build->components[i]);
        if (component) value += component->stats[stat];
    }
    if (stat == LEEKRL_STAT_LIFE && value < LEEKRL_BUILD_MIN_LIFE) return LEEKRL_BUILD_MIN_LIFE;
    return value;
}

static int chip_limit(const leekrl_build *build)
{
    int ram = leekrl_build_stat(build, LEEKRL_STAT_RAM);
    if (ram < 0) return 0;
    return ram < LEEKRL_BUILD_CHIPS ? ram : LEEKRL_BUILD_CHIPS;
}

static int contains(const int *list, int n, int value)
{
    int i;
    for (i = 0; i < n; ++i)
        if (list[i] == value) return 1;
    return 0;
}

/* Of a value in a list that holds it. */
static int position(const int *list, int n, int value)
{
    int i = 0;
    while (i < n - 1 && list[i] != value) ++i;
    return i;
}

/* ---- Randomness (splitmix64) --------------------------------------- */

static uint64_t draw(uint64_t *rng)
{
    uint64_t z = (*rng += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

/* In (0, 1]. */
static double draw_unit(uint64_t *rng)
{
    return (double)((draw(rng) >> 11) + 1) / 9007199254740992.0;
}

/* In [0, n). The modulo bias is negligible for these sizes. */
static int draw_below(uint64_t *rng, int n)
{
    return (int)(draw(rng) % (uint64_t)n);
}

/* ---- Pool ----------------------------------------------------------- */

static int drawable(const leekrl_component *component)
{
    size_t i;
    for (i = 0; i < sizeof(undrawn) / sizeof(undrawn[0]); ++i)
        if (!strcmp(component->name, undrawn[i])) return 0;
    return 1;
}

/* Whether a stat is one of the item-only stats of the bits of ignored. */
static int ignored_stat(int stat, unsigned ignored)
{
    int i;
    for (i = 0; i < ITEM_ONLY; ++i)
        if (item_only_stats[i] == stat) return (ignored >> i) & 1;
    return 0;
}

/* As much of every characteristic, and more of one, those ignored aside. */
static int dominates(const leekrl_component *a, const leekrl_component *b, unsigned ignored)
{
    int stat, more = 0;
    for (stat = 0; stat < LEEKRL_STAT_COUNT; ++stat) {
        if (ignored_stat(stat, ignored)) continue;
        if (a->stats[stat] < b->stats[stat]) return 0;
        more |= a->stats[stat] > b->stats[stat];
    }
    return more;
}

/* The characteristic an effect scales with, or -1. */
static int effect_stat(int effect)
{
    switch (effect) {
    case LW_EFFECT_TYPE_DAMAGE:
        return LEEKRL_STAT_STRENGTH;
    case LW_EFFECT_TYPE_HEAL: case LW_EFFECT_TYPE_VITALITY:
        return LEEKRL_STAT_WISDOM;
    case LW_EFFECT_TYPE_BUFF_STRENGTH: case LW_EFFECT_TYPE_BUFF_AGILITY:
    case LW_EFFECT_TYPE_BUFF_MP: case LW_EFFECT_TYPE_BUFF_TP:
    case LW_EFFECT_TYPE_BUFF_RESISTANCE: case LW_EFFECT_TYPE_BUFF_WISDOM:
    case LW_EFFECT_TYPE_AFTEREFFECT: case LW_EFFECT_TYPE_NOVA_DAMAGE:
    case LW_EFFECT_TYPE_NOVA_VITALITY:
        return LEEKRL_STAT_SCIENCE;
    case LW_EFFECT_TYPE_RELATIVE_SHIELD: case LW_EFFECT_TYPE_ABSOLUTE_SHIELD:
        return LEEKRL_STAT_RESISTANCE;
    case LW_EFFECT_TYPE_POISON: case LW_EFFECT_TYPE_SHACKLE_MP: case LW_EFFECT_TYPE_SHACKLE_TP:
    case LW_EFFECT_TYPE_SHACKLE_STRENGTH: case LW_EFFECT_TYPE_SHACKLE_MAGIC:
    case LW_EFFECT_TYPE_SHACKLE_AGILITY: case LW_EFFECT_TYPE_SHACKLE_WISDOM:
    case LW_EFFECT_TYPE_SUPERINFECTION:
        return LEEKRL_STAT_MAGIC;
    case LW_EFFECT_TYPE_DAMAGE_RETURN:
        return LEEKRL_STAT_AGILITY;
    case LW_EFFECT_TYPE_LIFE_DAMAGE:
        return LEEKRL_STAT_LIFE;
    default:
        return -1;
    }
}

/* Each characteristic its effects scale with gets an equal part of its cost. Damage
 * also depends on wisdom, which makes the caster steal life. */
static void profile(const LwAttack *attack, int cost, item_profile *item)
{
    int count = 0, i, stat;
    memset(item, 0, sizeof(*item));
    item->cost = cost;
    if (!attack) return;
    for (i = 0; i < lw_attack_get_effects_count(attack); ++i) {
        int effect = lw_effect_parameters_get_id(&lw_attack_get_effects(attack)[i]);
        stat = effect_stat(effect);
        if (stat >= 0 && !item->relies[stat]) {
            item->relies[stat] = 1;
            ++count;
        }
    }
    for (stat = 0; stat < LEEKRL_STAT_COUNT; ++stat)
        if (item->relies[stat]) item->use[stat] = (double)cost / count;
    if (item->relies[LEEKRL_STAT_STRENGTH]) item->relies[LEEKRL_STAT_WISDOM] = 1;
}

static int profile_items(leekrl_build_pool *pool)
{
    int i;
    double total = 0;
    pool->weapon_profiles = calloc((size_t)pool->n_weapons, sizeof(item_profile));
    pool->chip_profiles = calloc((size_t)pool->n_chips, sizeof(item_profile));
    if (!pool->weapon_profiles || !pool->chip_profiles) return 0;
    for (i = 0; i < pool->n_weapons; ++i) {
        LwWeapon *weapon = lw_weapons_get_weapon(pool->weapons[i]);
        if (!weapon) return 0;
        profile(lw_weapon_get_attack(weapon), lw_weapon_get_cost(weapon),
                &pool->weapon_profiles[i]);
        pool->weapon_profiles[i].level = leekrl_weapon_level(pool->weapons[i]);
        pool->weapon_profiles[i].legendary = leekrl_weapon_forgotten(pool->weapons[i]);
        total += pool->weapon_profiles[i].cost;
    }
    for (i = 0; i < pool->n_chips; ++i) {
        LwChip *chip = lw_chips_get_chip(pool->chips[i]);
        if (!chip) return 0;
        profile(lw_chip_get_attack(chip), lw_chip_get_cost(chip), &pool->chip_profiles[i]);
        total += pool->chip_profiles[i].cost;
    }
    pool->mean_cost = total / (pool->n_weapons + pool->n_chips);
    return pool->mean_cost > 0;
}

static int compare_components(leekrl_build_pool *pool)
{
    const leekrl_component *list = leekrl_components(&pool->n_components);
    size_t a, b, n = pool->n_components;
    unsigned ignored;
    if (n > MAX_CHOICES) return 0;
    pool->drawable = calloc(n ? n : 1, 1);
    pool->dominates = calloc(n ? (n * n) << ITEM_ONLY : 1, 1);
    if (!pool->drawable || !pool->dominates) return 0;
    for (a = 0; a < n; ++a) pool->drawable[a] = (unsigned char)drawable(&list[a]);
    for (ignored = 0; ignored < 1u << ITEM_ONLY; ++ignored)
        for (a = 0; a < n; ++a)
            for (b = 0; b < n; ++b)
                pool->dominates[(ignored * n + a) * n + b] = (unsigned char)(
                    pool->drawable[a] && pool->drawable[b] &&
                    dominates(&list[a], &list[b], ignored));
    return 1;
}

leekrl_build_pool *leekrl_build_pool_create(const leekrl_action_catalog *catalog)
{
    const leekrl_action *actions;
    leekrl_build_pool *pool;
    size_t i, n;
    int regular = 0;
    if (!catalog) return NULL;
    actions = leekrl_action_catalog_actions(catalog);
    n = leekrl_action_catalog_count(catalog);
    pool = calloc(1, sizeof(*pool));
    if (!pool) return NULL;
    /* An upper bound: every item has at least one action. */
    pool->weapons = malloc(n * sizeof(*pool->weapons));
    pool->chips = malloc(n * sizeof(*pool->chips));
    if (!pool->weapons || !pool->chips) {
        leekrl_build_pool_destroy(pool);
        return NULL;
    }
    for (i = 0; i < n; ++i) {
        /* Actions of an item are contiguous. */
        if (i && actions[i].kind == actions[i - 1].kind &&
            actions[i].item_id == actions[i - 1].item_id) continue;
        if (actions[i].kind == LEEKRL_ACTION_WEAPON) {
            pool->weapons[pool->n_weapons++] = actions[i].item_id;
            regular += !leekrl_weapon_forgotten(actions[i].item_id);
        } else if (actions[i].kind == LEEKRL_ACTION_CHIP) {
            pool->chips[pool->n_chips++] = actions[i].item_id;
        }
    }
    if (regular < LEEKRL_BUILD_WEAPONS || pool->n_chips < LEEKRL_BUILD_CHIPS ||
        pool->n_weapons > MAX_CHOICES || !profile_items(pool) || !compare_components(pool)) {
        leekrl_build_pool_destroy(pool);
        return NULL;
    }
    return pool;
}

void leekrl_build_pool_destroy(leekrl_build_pool *pool)
{
    if (!pool) return;
    free(pool->weapons);
    free(pool->chips);
    free(pool->weapon_profiles);
    free(pool->chip_profiles);
    free(pool->drawable);
    free(pool->dominates);
    free(pool);
}

/* ---- Random builds --------------------------------------------------- */

void leekrl_build_options_init(leekrl_build_options *options)
{
    int i;
    if (!options) return;
    options->skew = 2;
    for (i = 0; i < LEEKRL_STAT_COUNT; ++i) options->weights[i] = 1;
    options->weights[LEEKRL_STAT_CORES] = 0;
    options->weights[LEEKRL_STAT_FREQUENCY] = 0.2;
    options->tilt = 1;
}

static int valid_options(const leekrl_build_options *options)
{
    int i;
    if (!options || !isfinite(options->skew) || options->skew < 0 || options->skew > 10 ||
        !isfinite(options->tilt) || options->tilt < 0 || options->tilt > 10)
        return 0;
    for (i = 0; i < LEEKRL_STAT_COUNT; ++i)
        if (!isfinite(options->weights[i]) || options->weights[i] < 0 ||
            options->weights[i] > 1e6) return 0;
    return options->weights[LEEKRL_STAT_LIFE] > 0;
}

/* factor: what multiplies the share of each stat, or NULL. */
static void spend_capital(const leekrl_build_options *options, const double *factor,
                          uint64_t *rng, leekrl_build *build)
{
    double share[LEEKRL_STAT_COUNT], sum = 0;
    int remaining = LEEKRL_BUILD_CAPITAL, stat;
    for (stat = 0; stat < LEEKRL_STAT_COUNT; ++stat) {
        /* The small constant keeps every share of a wanted stat positive. */
        share[stat] = options->weights[stat] * (factor ? factor[stat] : 1) *
                      (pow(-log(draw_unit(rng)), options->skew) + 1e-9);
        sum += share[stat];
    }
    for (stat = 0; stat < LEEKRL_STAT_COUNT; ++stat) {
        int budget = (int)(LEEKRL_BUILD_CAPITAL * (share[stat] / sum));
        const cost_step *step;
        while ((step = next_step(stat, build->bought[stat]))->capital <= budget &&
               step->capital <= remaining) {
            build->bought[stat] += step->gain;
            budget -= step->capital;
            remaining -= step->capital;
        }
    }
    /* Leftovers: one purchase at a time, among the affordable stats. Life
     * always is, as a purchase costs 1. */
    while (remaining > 0) {
        double pick;
        int last = -1;
        sum = 0;
        for (stat = 0; stat < LEEKRL_STAT_COUNT; ++stat)
            if (next_step(stat, build->bought[stat])->capital <= remaining) sum += share[stat];
        pick = draw_unit(rng) * sum;
        for (stat = 0; stat < LEEKRL_STAT_COUNT; ++stat) {
            if (share[stat] <= 0 ||
                next_step(stat, build->bought[stat])->capital > remaining) continue;
            last = stat;
            pick -= share[stat];
            if (pick <= 0) break;
        }
        remaining -= next_step(last, build->bought[last])->capital;
        build->bought[last] += next_step(last, build->bought[last])->gain;
    }
}

int leekrl_build_random(const leekrl_build_pool *pool, const leekrl_build_options *options,
                        uint64_t *rng, leekrl_build *build)
{
    const leekrl_component *components;
    size_t n_components, i;
    int n = 0, forgotten = 0, limit, available = 0;
    if (!pool || !rng || !build || !valid_options(options)) return 0;
    components = leekrl_components(&n_components);
    for (i = 0; i < n_components; ++i) available += drawable(&components[i]);
    if (available < LEEKRL_BUILD_COMPONENTS) return 0;
    memset(build, 0, sizeof(*build));
    while (n < LEEKRL_BUILD_COMPONENTS) {
        const leekrl_component *component =
            &components[draw_below(rng, (int)n_components)];
        if (drawable(component) && !contains(build->components, n, component->id))
            build->components[n++] = component->id;
    }
    spend_capital(options, NULL, rng, build);
    for (n = 0; n < LEEKRL_BUILD_WEAPONS;) {
        int id = pool->weapons[draw_below(rng, pool->n_weapons)];
        int legendary = leekrl_weapon_forgotten(id);
        if (contains(build->weapons, n, id) || (legendary && forgotten)) continue;
        forgotten |= legendary;
        build->weapons[n++] = id;
    }
    limit = chip_limit(build);
    while (build->n_chips < limit) {
        int id = pool->chips[draw_below(rng, pool->n_chips)];
        if (!contains(build->chips, build->n_chips, id)) build->chips[build->n_chips++] = id;
    }
    return 1;
}

/* ---- Semi-random builds ---------------------------------------------- */

/* A position drawn in proportion to weights, none negative, their sum positive. */
static int draw_weighted(uint64_t *rng, const double *weights, int n)
{
    double sum = 0, pick;
    int i, last = -1;
    for (i = 0; i < n; ++i) sum += weights[i];
    pick = draw_unit(rng) * sum;
    for (i = 0; i < n; ++i) {
        if (weights[i] <= 0) continue;
        last = i;
        pick -= weights[i];
        if (pick <= 0) break;
    }
    return last;
}

static void fill_chips(const leekrl_build_pool *pool, uint64_t *rng, leekrl_build *build)
{
    int limit = chip_limit(build);
    while (build->n_chips < limit) {
        int id = pool->chips[draw_below(rng, pool->n_chips)];
        if (!contains(build->chips, build->n_chips, id)) build->chips[build->n_chips++] = id;
    }
}

/* What the weapons and chips of a build use: their TP cost spent on what each stat scales
 * with, and their total cost. Returns the item-only stats that none depends on, as bits. */
static unsigned items_use(const leekrl_build_pool *pool, const leekrl_build *build,
                          double *use, double *cost)
{
    int n, stat, relied[LEEKRL_STAT_COUNT];
    unsigned ignored = 0;
    *cost = 0;
    for (stat = 0; stat < LEEKRL_STAT_COUNT; ++stat) use[stat] = relied[stat] = 0;
    for (n = 0; n < LEEKRL_BUILD_WEAPONS + build->n_chips; ++n) {
        const item_profile *item = n < LEEKRL_BUILD_WEAPONS
            ? &pool->weapon_profiles[position(pool->weapons, pool->n_weapons, build->weapons[n])]
            : &pool->chip_profiles[position(pool->chips, pool->n_chips,
                                            build->chips[n - LEEKRL_BUILD_WEAPONS])];
        for (stat = 0; stat < LEEKRL_STAT_COUNT; ++stat) {
            use[stat] += item->use[stat];
            relied[stat] |= item->relies[stat];
        }
        *cost += item->cost;
    }
    for (n = 0; n < ITEM_ONLY; ++n)
        if (!relied[item_only_stats[n]]) ignored |= 1u << n;
    return ignored;
}

int leekrl_build_semi_random(const leekrl_build_pool *pool,
                             const leekrl_build_options *options, uint64_t *rng,
                             leekrl_build *build)
{
    const leekrl_component *components;
    leekrl_build_options spread;
    double weights[MAX_CHOICES], factor[LEEKRL_STAT_COUNT], use[LEEKRL_STAT_COUNT], cost;
    double unused;
    size_t n_components, a, b;
    unsigned ignored;
    int n, i, stat, forgotten = 0, available = 0, items;
    if (!pool || !rng || !build || !valid_options(options)) return 0;
    components = leekrl_components(&n_components);
    if (n_components != pool->n_components) return 0;
    for (a = 0; a < n_components; ++a) available += pool->drawable[a];
    if (available < LEEKRL_BUILD_COMPONENTS) return 0;
    memset(build, 0, sizeof(*build));
    unused = pow(0.1, options->tilt); /* dominated components, and stats nothing uses */
    for (n = 0; n < LEEKRL_BUILD_WEAPONS; ++n) {
        for (i = 0; i < pool->n_weapons; ++i) {
            const item_profile *weapon = &pool->weapon_profiles[i];
            weights[i] = contains(build->weapons, n, pool->weapons[i]) ||
                (weapon->legendary && forgotten) ? 0 :
                1 + 1.5 * options->tilt * (weapon->level > 1 ? weapon->level - 1 : 0) / 300.0;
        }
        i = draw_weighted(rng, weights, pool->n_weapons);
        build->weapons[n] = pool->weapons[i];
        forgotten |= pool->weapon_profiles[i].legendary;
    }
    /* The chips that the base RAM allows: no component lowers it. */
    fill_chips(pool, rng, build);
    ignored = items_use(pool, build, use, &cost);
    for (n = 0; n < LEEKRL_BUILD_COMPONENTS; ++n) {
        const unsigned char *dominance = pool->dominates + ignored * n_components * n_components;
        for (b = 0; b < n_components; ++b) {
            weights[b] = pool->drawable[b] && !contains(build->components, n, components[b].id);
            for (a = 0; a < n_components && weights[b] == 1; ++a)
                if (dominance[a * n_components + b] &&
                    !contains(build->components, n, components[a].id)) weights[b] = unused;
        }
        build->components[n] = components[draw_weighted(rng, weights, (int)n_components)].id;
    }
    /* Those that the RAM of the components allows. */
    fill_chips(pool, rng, build);
    ignored = items_use(pool, build, use, &cost);
    items = LEEKRL_BUILD_WEAPONS + build->n_chips;
    for (stat = 0; stat < LEEKRL_STAT_COUNT; ++stat)
        factor[stat] = (ignored_stat(stat, ignored) ? unused : 1) +
                       (cost > 0 ? 6 * options->tilt * use[stat] / cost : 0);
    /* Using any item takes TP. */
    factor[LEEKRL_STAT_TP] = 1 + 6 * options->tilt * (cost / items) / pool->mean_cost;
    spread = *options;
    spread.skew = options->skew / (1 + options->tilt);
    spend_capital(&spread, factor, rng, build);
    fill_chips(pool, rng, build);
    return 1;
}

/* ---- Validation and conversion --------------------------------------- */

static int invalid(char *error, size_t size, const char *message, int value)
{
    if (error && size) snprintf(error, size, "%s (%d)", message, value);
    return 0;
}

int leekrl_build_validate(const leekrl_build_pool *pool, const leekrl_build *build,
                          char *error, size_t error_size)
{
    int i, total = 0, forgotten = 0;
    if (error && error_size) error[0] = 0;
    if (!pool || !build) return invalid(error, error_size, "missing argument", 0);
    for (i = 0; i < LEEKRL_BUILD_COMPONENTS; ++i) {
        if (!find_component(build->components[i]))
            return invalid(error, error_size, "unknown component", build->components[i]);
        if (contains(build->components, i, build->components[i]))
            return invalid(error, error_size, "duplicate component", build->components[i]);
    }
    for (i = 0; i < LEEKRL_STAT_COUNT; ++i) {
        int cost = leekrl_build_cost((leekrl_stat)i, build->bought[i]);
        if (cost < 0) return invalid(error, error_size, "impossible purchase of stat", i);
        total += cost;
    }
    if (total != LEEKRL_BUILD_CAPITAL)
        return invalid(error, error_size, "wrong amount of capital spent", total);
    for (i = 0; i < LEEKRL_BUILD_WEAPONS; ++i) {
        int id = build->weapons[i];
        if (!contains(pool->weapons, pool->n_weapons, id))
            return invalid(error, error_size, "weapon not allowed", id);
        if (contains(build->weapons, i, id))
            return invalid(error, error_size, "duplicate weapon", id);
        forgotten += leekrl_weapon_forgotten(id);
    }
    if (forgotten > 1) return invalid(error, error_size, "too many forgotten weapons", forgotten);
    if (build->n_chips < 0 || build->n_chips > chip_limit(build))
        return invalid(error, error_size, "wrong number of chips", build->n_chips);
    for (i = 0; i < build->n_chips; ++i) {
        int id = build->chips[i];
        if (!contains(pool->chips, pool->n_chips, id))
            return invalid(error, error_size, "chip not allowed", id);
        if (contains(build->chips, i, id))
            return invalid(error, error_size, "duplicate chip", id);
    }
    return 1;
}

void leekrl_build_to_entity(const leekrl_build *build, int id, LwEntityInfo *info)
{
    int i;
    lw_entity_info_init(info);
    info->id = id;
    info->type = LW_ENTITY_TYPE_LEEK;
    info->level = LEEKRL_BUILD_LEVEL;
    info->life = leekrl_build_stat(build, LEEKRL_STAT_LIFE);
    info->strength = leekrl_build_stat(build, LEEKRL_STAT_STRENGTH);
    info->wisdom = leekrl_build_stat(build, LEEKRL_STAT_WISDOM);
    info->agility = leekrl_build_stat(build, LEEKRL_STAT_AGILITY);
    info->resistance = leekrl_build_stat(build, LEEKRL_STAT_RESISTANCE);
    info->science = leekrl_build_stat(build, LEEKRL_STAT_SCIENCE);
    info->magic = leekrl_build_stat(build, LEEKRL_STAT_MAGIC);
    info->frequency = leekrl_build_stat(build, LEEKRL_STAT_FREQUENCY);
    info->cores = leekrl_build_stat(build, LEEKRL_STAT_CORES);
    info->ram = leekrl_build_stat(build, LEEKRL_STAT_RAM);
    info->tp = leekrl_build_stat(build, LEEKRL_STAT_TP);
    info->mp = leekrl_build_stat(build, LEEKRL_STAT_MP);
    for (i = 0; i < LEEKRL_BUILD_WEAPONS; ++i) info->weapons[info->n_weapons++] = build->weapons[i];
    for (i = 0; i < build->n_chips; ++i) info->chips[info->n_chips++] = build->chips[i];
}
