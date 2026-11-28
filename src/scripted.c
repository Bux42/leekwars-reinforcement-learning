#include "leekrl/scripted.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lw_cell.h"
#include "lw_entity.h"
#include "lw_fight.h"
#include "lw_los.h"
#include "lw_map.h"
#include "lw_pathfinding.h"
#include "lw_state.h"

#define DEATH 1e6
#define SUMMON_WEIGHT 0.3
#define SIGHT_MOVES 8   /* moves looked at further, at most */

typedef struct {
    LwState state;
    LwFight fight;
} sandbox;

typedef struct {
    const leekrl_action_catalog *catalog;
    const leekrl_action *actions;
    int team;
    uint64_t seed;
    sandbox *boxes;    /* two: a move, then a cast after it */
    uint8_t *mask;
    char *error;
    size_t error_size;
} context;

static uint64_t mix(uint64_t z)
{
    z += UINT64_C(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static int fail(context *c, const char *message)
{
    if (c->error && c->error_size) snprintf(c->error, c->error_size, "%s", message);
    return 0;
}

/* Life and absolute shield of a team, minus those of the other one. */
static double value(const LwState *state, int team)
{
    double total = 0;
    int i;
    for (i = 0; i < state->n_entities; ++i) {
        const LwEntity *e = state->m_entities[i];
        double sign = lw_entity_get_team(e) == team ? 1 : -1;
        if (lw_entity_is_dead(e)) {
            if (!lw_entity_is_summon(e)) total -= sign * DEATH;
            continue;
        }
        total += sign * (lw_entity_is_summon(e) ? SUMMON_WEIGHT : 1) *
                 (lw_entity_get_life(e) + lw_entity_get_absolute_shield(e));
    }
    return total;
}

/* Plays an action on a copy of a fight, with random numbers of its own. The copy's actor
 * through actor_out. */
static int play(context *c, sandbox *box, LwFight *fight, const leekrl_action *action,
                uint64_t salt, LwEntity **actor_out)
{
    LwEntity *actor;
    int result;
    if (!lw_fight_step_clone(&box->fight, &box->state, fight)) return fail(c, "cannot copy");
    box->state.rng_n = mix(c->seed ^ mix(salt));
    actor = lw_fight_step_current(&box->fight);
    if (!actor) {
        lw_state_dispose(&box->state);
        return fail(c, "no actor in the copy");
    }
    if (leekrl_action_execute(&box->fight, actor, action, &result) != LEEKRL_ACTION_OK) {
        lw_state_dispose(&box->state);
        return fail(c, "cannot play an action on a copy");
    }
    if (actor_out) *actor_out = actor;
    return 1;
}

/* The cast that raises the value most, and by how much, among legal actions; -1 if none
 * raises it. */
static int best_cast(context *c, LwFight *fight, const int16_t *legal, int n, int depth,
                     double *gain, long *chosen)
{
    double before = value(lw_fight_get_state(fight), c->team);
    int i;
    *gain = 0;
    *chosen = -1;
    for (i = 0; i < n; ++i) {
        const leekrl_action *action = &c->actions[legal[i]];
        double after;
        if (action->kind != LEEKRL_ACTION_WEAPON && action->kind != LEEKRL_ACTION_CHIP)
            continue;
        if (!play(c, &c->boxes[depth], fight, action, (uint64_t)legal[i] * 2 + (uint64_t)depth,
                  NULL)) return 0;
        after = value(&c->boxes[depth].state, c->team);
        lw_state_dispose(&c->boxes[depth].state);
        if (after - before > *gain) {
            *gain = after - before;
            *chosen = legal[i];
        }
    }
    return 1;
}

static LwCell *destination(LwFight *fight, const LwEntity *actor, const leekrl_action *move)
{
    LwMap *map = lw_state_get_map(lw_fight_get_state(fight));
    return lw_map_get_cell_xy(map, actor->cell->x + move->dx, actor->cell->y + move->dy);
}

static const LwEntity *enemy_leek(LwFight *fight, int team)
{
    LwState *state = lw_fight_get_state(fight);
    int i;
    for (i = 0; i < state->n_entities; ++i) {
        const LwEntity *e = state->m_entities[i];
        if (lw_entity_get_team(e) != team && !lw_entity_is_summon(e) && !lw_entity_is_dead(e))
            return e;
    }
    return NULL;
}

/* The legal move that brings the actor closest to a cell, if closer than now. */
static long approach(context *c, LwFight *fight, const LwEntity *actor, const LwCell *target,
                     const int16_t *legal, int n)
{
    int best = lw_pathfinding_get_case_distance(actor->cell, target), i;
    long chosen = -1;
    for (i = 0; i < n; ++i) {
        const leekrl_action *action = &c->actions[legal[i]];
        LwCell *cell;
        int distance;
        if (action->kind != LEEKRL_ACTION_MOVE) continue;
        cell = destination(fight, actor, action);
        if (!cell) continue;
        distance = lw_pathfinding_get_case_distance(cell, target);
        if (distance < best) {
            best = distance;
            chosen = legal[i];
        }
    }
    return chosen;
}

static int in_sight(LwFight *fight, const LwCell *from, const LwCell *to, const LwCell *left)
{
    LwMap *map = lw_state_get_map(lw_fight_get_state(fight));
    return lw_map_verify_los_with_ignored(map, from, to, NULL, &left->id, 1);
}

/* Level 2 without a cast from here: the move after which a cast raises the value most,
 * among moves from which the enemy leek is in sight, the closest to it first. */
static int move_to_cast(context *c, LwFight *fight, const LwEntity *actor, const LwEntity *enemy,
                        const int16_t *legal, int n, long *chosen)
{
    int16_t candidates[SIGHT_MOVES];
    int distances[SIGHT_MOVES], found = 0, i, k;
    double best = 0;
    *chosen = -1;
    for (i = 0; i < n; ++i) {
        const leekrl_action *action = &c->actions[legal[i]];
        LwCell *cell;
        int distance;
        if (action->kind != LEEKRL_ACTION_MOVE) continue;
        cell = destination(fight, actor, action);
        if (!cell || !in_sight(fight, cell, enemy->cell, actor->cell)) continue;
        distance = lw_pathfinding_get_case_distance(cell, enemy->cell);
        /* Kept sorted by distance, the SIGHT_MOVES closest. */
        for (k = found; k > 0 && distances[k - 1] > distance; --k) {
            if (k < SIGHT_MOVES) {
                candidates[k] = candidates[k - 1];
                distances[k] = distances[k - 1];
            }
        }
        if (k < SIGHT_MOVES) {
            candidates[k] = legal[i];
            distances[k] = distance;
            if (found < SIGHT_MOVES) ++found;
        }
    }
    for (k = 0; k < found; ++k) {
        LwEntity *moved;
        LwFight *after = &c->boxes[0].fight;
        leekrl_action_status status;
        int16_t casts[4096];
        int n_casts = 0;
        size_t j, count = leekrl_action_catalog_count(c->catalog);
        double gain;
        long cast;
        if (!play(c, &c->boxes[0], fight, &c->actions[candidates[k]], candidates[k] * 2 + 1,
                  &moved)) return 0;
        if (lw_entity_is_dead(moved) || lw_state_is_finished(&c->boxes[0].state)) {
            /* The move itself decided: a plant's zone, for instance. */
            gain = value(&c->boxes[0].state, c->team) -
                   value(lw_fight_get_state(fight), c->team);
            lw_state_dispose(&c->boxes[0].state);
            if (gain > best) {
                best = gain;
                *chosen = candidates[k];
            }
            continue;
        }
        status = leekrl_action_catalog_trimmed_mask(c->catalog, after, moved, LEEKRL_TRIM_HARMFUL,
                                                    c->mask);
        if (status != LEEKRL_ACTION_OK) {
            lw_state_dispose(&c->boxes[0].state);
            if (c->error && c->error_size)
                snprintf(c->error, c->error_size, "cannot compute the mask of a copy: %s",
                         leekrl_action_status_string(status));
            return 0;
        }
        for (j = 0; j < count && n_casts < 4096; ++j)
            if (c->mask[j] && (c->actions[j].kind == LEEKRL_ACTION_WEAPON ||
                               c->actions[j].kind == LEEKRL_ACTION_CHIP))
                casts[n_casts++] = (int16_t)j;
        if (!best_cast(c, after, casts, n_casts, 1, &gain, &cast)) {
            lw_state_dispose(&c->boxes[0].state);
            return 0;
        }
        lw_state_dispose(&c->boxes[0].state);
        if (gain > best) {
            best = gain;
            *chosen = candidates[k];
        }
    }
    return 1;
}

/* Level 2 after casting: a move out of the enemy leek's sight, the closest to it. */
static long hide(context *c, LwFight *fight, const LwEntity *actor, const LwEntity *enemy,
                 const int16_t *legal, int n)
{
    int best = -1, i;
    long chosen = -1;
    for (i = 0; i < n; ++i) {
        const leekrl_action *action = &c->actions[legal[i]];
        LwCell *cell;
        int distance;
        if (action->kind != LEEKRL_ACTION_MOVE) continue;
        cell = destination(fight, actor, action);
        if (!cell || in_sight(fight, enemy->cell, cell, actor->cell)) continue;
        distance = lw_pathfinding_get_case_distance(cell, enemy->cell);
        if (best < 0 || distance < best) {
            best = distance;
            chosen = legal[i];
        }
    }
    return chosen;
}

long leekrl_scripted_choose(const leekrl_action_catalog *catalog, int level, LwFight *fight,
                            LwEntity *actor, const int16_t *legal, int n_legal, uint64_t seed,
                            char *error, size_t error_size)
{
    context c;
    const LwEntity *enemy;
    double gain;
    long chosen = -1, end = -1;
    int i, ok = 1;
    if (error && error_size) error[0] = 0;
    if (!catalog || !fight || !actor || !actor->cell || !legal || n_legal < 1 || level < 1 ||
        level > LEEKRL_SCRIPTED_LEVELS) {
        if (error && error_size) snprintf(error, error_size, "invalid argument");
        return -1;
    }
    memset(&c, 0, sizeof(c));
    c.catalog = catalog;
    c.actions = leekrl_action_catalog_actions(catalog);
    c.team = lw_entity_get_team(actor);
    c.seed = seed;
    c.error = error;
    c.error_size = error_size;
    c.boxes = calloc(2, sizeof(*c.boxes));
    c.mask = malloc(leekrl_action_catalog_count(catalog));
    if (!c.boxes || !c.mask) {
        free(c.boxes);
        free(c.mask);
        if (error && error_size) snprintf(error, error_size, "out of memory");
        return -1;
    }
    for (i = 0; i < n_legal; ++i)
        if (c.actions[legal[i]].kind == LEEKRL_ACTION_END_TURN) end = legal[i];
    enemy = enemy_leek(fight, c.team);
    ok = best_cast(&c, fight, legal, n_legal, 0, &gain, &chosen);
    if (ok && chosen < 0 && enemy && enemy->cell) {
        if (level >= 2) {
            ok = move_to_cast(&c, fight, actor, enemy, legal, n_legal, &chosen);
            if (ok && chosen < 0 && lw_entity_get_tp(actor) < lw_entity_get_total_tp(actor))
                chosen = hide(&c, fight, actor, enemy, legal, n_legal);
        }
        if (ok && chosen < 0) chosen = approach(&c, fight, actor, enemy->cell, legal, n_legal);
    }
    free(c.boxes);
    free(c.mask);
    if (!ok) return -1;
    return chosen >= 0 ? chosen : end;
}
