#include "leekrl/vec.h"

#include "leekrl/actions.h"
#include "leekrl/plant_ai.h"
#include "leekrl/record.h"
#include "leekrl/scripted.h"
#include "leekrl/rules.h"
#include "leekrl/symmetry.h"
#include "leekrl/threads.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lw_area.h"
#include "lw_entity.h"
#include "lw_fight.h"
#include "lw_generator.h"
#include "lw_los.h"
#include "lw_map.h"
#include "lw_outcome.h"
#include "lw_pathfinding.h"
#include "lw_scenario.h"
#include "lw_state.h"

#define MAX_REDRAWS 1000
#define MAX_RESTARTS 1000
#define MAX_ACTIONS 16384

#if defined(_MSC_VER)
#define THREAD_LOCAL __declspec(thread)
#else
#define THREAD_LOCAL __thread
#endif

/* Mask of the decision being prepared, one byte per action, not turned. One per thread and
 * not per environment: it stays in the processor's cache. */
static THREAD_LOCAL uint8_t thread_mask[MAX_ACTIONS];

typedef struct {
    leekrl_vec *vec;
    int index;
    uint64_t rng;
    LwGenerator generator;
    LwScenario scenario;
    LwState state;
    LwFight fight;
    LwOutcome outcome;
    int scenario_ready;
    int started;
    leekrl_reward_tracker rewards;
    leekrl_obstacles obstacles;
    int16_t *list;               /* legal actions, turned */
    int n_list;
    int16_t held[LEEKRL_OBS_MAX_HELD];
    int n_held;
    int8_t seen_dx[LEEKRL_VEC_MAX_SIGHT], seen_dy[LEEKRL_VEC_MAX_SIGHT]; /* not turned */
    int16_t sight[LEEKRL_VEC_MAX_SIGHT];
    int n_sight;
    int symmetry;
    const LwEntity *moved;       /* entity that has just moved, and must not move again */
    int decisions[2];
    int known[2];
    int redrawn;
    int start_life[2];
    int fight_seed;
    int report_seed;             /* fight_seed of the fight of the report */
    int recording;               /* record the fights that start */
    int sides[2];                /* known build + 1 of each team in this environment, or 0 */
    int recorded;                /* this fight is being recorded */
    void *scripted_memory[2];    /* what the classic AI of each team keeps between decisions */
    int report;                  /* 1 if the fight that ended at the last call is recorded,
                                  * -1 if its record is incomplete */
    leekrl_record record;
    char error[192];
} environment;

struct leekrl_vec {
    leekrl_vec_options options;
    leekrl_vec_buffers buffers;
    leekrl_action_catalog *catalog;
    leekrl_observer *observer;
    leekrl_build_pool *pool;
    leekrl_threads *threads;
    environment **envs;
    size_t actions;
    size_t equip;               /* first equip action: they are last */
    size_t floats;
    /* Index of each action once turned, and the other way round, by symmetry. */
    int16_t *turned[LEEKRL_SYMMETRIES];
    int16_t *original[LEEKRL_SYMMETRIES];
    leekrl_build *known;
    double *weights;
    double total_weight;
    int n_known;
    const int32_t *chosen;
    /* The call of the classic AIs under way. */
    int scripted_level;
    const uint8_t *scripted_rows;
    int32_t *scripted_actions;
    void *branch;            /* the branch_call under way */
    int ready;
    char error[256];
};

void leekrl_vec_options_init(leekrl_vec_options *options)
{
    if (!options) return;
    memset(options, 0, sizeof(*options));
    options->envs = 1;
    options->threads = 1;
    options->known_probability = 0.1;
    options->semi_random = 0.5;
    options->skip_forced = 1;
    options->trim = LEEKRL_TRIM_HARMFUL;
    options->face_enemy = 1;
    leekrl_build_options_init(&options->builds);
    leekrl_reward_options_init(&options->rewards);
}

static uint64_t draw(uint64_t *rng)
{
    uint64_t z = (*rng += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static double draw_unit(uint64_t *rng)
{
    return (double)(draw(rng) >> 11) / 9007199254740992.0;
}

static int fail(environment *env, const char *message, const char *detail)
{
    snprintf(env->error, sizeof(env->error), "environment %d, fight seed %d, turn %d: %s%s%s",
             env->index, env->fight_seed,
             env->started ? lw_fight_get_turn(&env->fight) : 0, message,
             detail && *detail ? ": " : "", detail ? detail : "");
    return 0;
}

/* ---- Fights ----------------------------------------------------------- */

static void stop_fight(environment *env)
{
    if (env->started) lw_state_dispose(&env->state);
    if (env->scenario_ready) lw_scenario_dispose(&env->scenario);
    env->started = env->scenario_ready = 0;
}

static int choose_build(environment *env, int team, leekrl_build *build)
{
    leekrl_vec *vec = env->vec;
    int fixed = env->sides[team] ? env->sides[team] : vec->options.known_sides[team];
    env->known[team] = 0;
    if (fixed) {
        if (fixed < 0 || fixed > vec->n_known) return 0;
        *build = vec->known[fixed - 1];
        env->known[team] = fixed;
        return 1;
    }
    if (vec->n_known && draw_unit(&env->rng) < vec->options.known_probability) {
        double pick = draw_unit(&env->rng) * vec->total_weight;
        int i = 0;
        while (i < vec->n_known - 1 && pick >= vec->weights[i]) pick -= vec->weights[i++];
        *build = vec->known[i];
        env->known[team] = i + 1;
        return 1;
    }
    /* Without semi-random builds, random ones are drawn as they were before them. */
    if (vec->options.semi_random > 0 && draw_unit(&env->rng) < vec->options.semi_random)
        return leekrl_build_semi_random(vec->pool, &vec->options.builds, &env->rng, build);
    return leekrl_build_random(vec->pool, &vec->options.builds, &env->rng, build);
}

static int vec_known_sides_wrong(const environment *env, int team)
{
    int fixed = env->sides[team] ? env->sides[team] : env->vec->options.known_sides[team];
    return fixed < 0 || fixed > env->vec->n_known;
}

static LwEntity *leek_in(const LwState *state, int team)
{
    int i;
    for (i = 0; i < state->n_entities; ++i) {
        LwEntity *e = state->m_entities[i];
        if (!lw_entity_is_summon(e) && lw_entity_get_team(e) == team) return e;
    }
    return NULL;
}

static LwEntity *leek_of(environment *env, int team)
{
    return leek_in(&env->state, team);
}

static int start_fight(environment *env)
{
    leekrl_build builds[2];
    int team, mirrored = 0;
    /* Without mirrors, nothing is drawn for them: fights stay as they were. A side given its
     * build (known_sides, or the environment's own sides) keeps it. */
    int fixed = env->sides[1] ? env->sides[1] : env->vec->options.known_sides[1];
    if (env->vec->options.mirror > 0 && !fixed)
        mirrored = draw_unit(&env->rng) < env->vec->options.mirror;
    for (team = 0; team < (mirrored ? 1 : 2); ++team)
        if (!choose_build(env, team, &builds[team]))
            return fail(env, vec_known_sides_wrong(env, team) ? "no such known build" :
                        "no random build", NULL);
    if (mirrored) {
        builds[1] = builds[0];
        env->known[1] = env->known[0];
    }
    env->redrawn = 0;
    for (;;) {
        LwEntity *a, *b;
        stop_fight(env);
        env->fight_seed = (int)(draw(&env->rng) & 0x7fffffff);
        lw_scenario_init(&env->scenario);
        env->scenario_ready = 1;
        env->scenario.seed = env->fight_seed;
        for (team = 0; team < 2; ++team) {
            LwEntityInfo info;
            leekrl_build_to_entity(&builds[team], team + 1, &info);
            if (!lw_scenario_add_entity(&env->scenario, team, &info))
                return fail(env, "scenario refused a leek", NULL);
        }
        memset(&env->state, 0, sizeof(env->state));
        memset(&env->fight, 0, sizeof(env->fight));
        if (lw_generator_prepare_scenario(&env->generator, &env->scenario, NULL, NULL, NULL,
                                          &env->state, &env->fight, &env->outcome))
            return fail(env, "scenario refused", NULL);
        env->started = 1;
        /* Without a record, nobody reads the action log. */
        env->state.actions.stream.enabled = env->recording;
        if (lw_fight_step_start(&env->fight))
            return fail(env, "fight cannot start", lw_state_get_fatal_error_message(&env->state));
        a = leek_of(env, 0);
        b = leek_of(env, 1);
        if (!a || !b || !lw_entity_get_cell(a) || !lw_entity_get_cell(b))
            return fail(env, "missing leek", NULL);
        /* The generator keeps its last try when it finds no connected map. */
        if (lw_entity_get_cell(a)->composante == lw_entity_get_cell(b)->composante) break;
        if (++env->redrawn > MAX_REDRAWS) return fail(env, "no connected map", NULL);
    }
    for (team = 0; team < 2; ++team) {
        env->decisions[team] = 0;
        env->start_life[team] = lw_entity_get_total_life(leek_of(env, team));
    }
    env->moved = NULL;
    env->recorded = env->recording;
    if (env->recorded) leekrl_record_start(&env->record, &env->state);
    if (!leekrl_obstacles_find(&env->fight, &env->obstacles))
        return fail(env, "map too large", NULL);
    leekrl_reward_start(&env->rewards, &env->vec->options.rewards, &env->fight);
    return 1;
}

static int finish_fight(environment *env)
{
    leekrl_vec *vec = env->vec;
    float *parts = vec->buffers.end_rewards + 2 * LEEKRL_REWARD_PARTS * (size_t)env->index;
    float *episode = vec->buffers.episode + LEEKRL_EPISODE_SIZE * (size_t)env->index;
    int team;
    for (team = 0; team < 2; ++team) {
        LwEntity *leek = leek_of(env, team);
        leekrl_reward_step(&env->rewards, &vec->options.rewards, &env->fight, team,
                           parts + team * LEEKRL_REWARD_PARTS);
        episode[LEEKRL_EPISODE_LIFE + team] =
            leek && env->start_life[team] > 0
                ? (float)lw_entity_get_life(leek) / (float)env->start_life[team] : 0;
        episode[LEEKRL_EPISODE_DECISIONS + team] = (float)env->decisions[team];
        episode[LEEKRL_EPISODE_ACTIONS + team] = (float)env->rewards.actions[team];
        episode[LEEKRL_EPISODE_KNOWN + team] = (float)env->known[team];
    }
    if (lw_fight_step_finish(&env->fight, 0))
        return fail(env, "fight cannot finish", lw_state_get_fatal_error_message(&env->state));
    if (env->recorded) {
        env->report = leekrl_record_finish(&env->record, &env->state) ? 1 : -1;
        env->report_seed = env->fight_seed;
    }
    for (team = 0; team < 2; ++team)
        leekrl_reward_end(&env->rewards, &vec->options.rewards, &env->fight, team,
                          parts + team * LEEKRL_REWARD_PARTS);
    episode[LEEKRL_EPISODE_TURNS] = (float)lw_fight_get_turn(&env->fight);
    episode[LEEKRL_EPISODE_WINNER] = (float)lw_fight_get_winner(&env->fight);
    episode[LEEKRL_EPISODE_REDRAWN] = (float)env->redrawn;
    vec->buffers.done[env->index] = 1;
    return 1;
}

/* ---- Decisions -------------------------------------------------------- */

/* Equipping ends the turn: it only spends TP that no cast could, so it is not legal
 * while one is. */
static void equip_when_nothing_else(const leekrl_vec *vec, uint8_t *legal)
{
    size_t casts = 1 + LEEKRL_MOVE_ACTION_COUNT;
    if (vec->equip > casts && memchr(legal + casts, 1, vec->equip - casts))
        memset(legal + vec->equip, 0, vec->actions - vec->equip);
}

static int only_end_turn(const uint8_t *legal, size_t count)
{
    return !memchr(legal + 1, 1, count - 1);
}

/* Whether the path of a move can matter: it could enter the zone of a plant that the
 * entity has not awakened yet. */
static int path_matters(const LwState *state, LwEntity *actor, int mp)
{
    int i, k;
    for (i = 0; i < state->order.n_leeks; ++i) {
        const LwEntity *plant = state->order.leeks[i];
        if (plant->awakening_zone <= 0 || !plant->cell ||
            lw_pathfinding_get_case_distance(actor->cell, plant->cell) >
                plant->awakening_zone + mp) continue;
        for (k = 0; k < plant->n_awakened_by; ++k)
            if (plant->awakened_by[k] == lw_entity_get_fid(actor)) break;
        if (k == plant->n_awakened_by) return 1;
    }
    return 0;
}

/* Cells the actor can move to, its own included, from which the enemy leek is in its
 * line of sight once it has left its cell. legal: before moves are forbidden. */
static int sight_in(const leekrl_vec *vec, LwState *state, LwEntity *actor,
                    const uint8_t *legal, int8_t *seen_dx, int8_t *seen_dy)
{
    const leekrl_action *actions = leekrl_action_catalog_actions(vec->catalog);
    LwMap *map = state->map;
    const LwEntity *enemy = leek_in(state, 1 - lw_entity_get_team(actor));
    LwCell *from = actor->cell, *target;
    int i, n = 0;
    if (!enemy || !enemy->cell || lw_entity_is_dead(enemy) || !from) return 0;
    target = enemy->cell;
    for (i = 0; i <= LEEKRL_MOVE_ACTION_COUNT; ++i) {
        LwCell *cell = from;
        int dx = 0, dy = 0;
        if (i) {
            if (!legal[i]) continue;
            dx = actions[i].dx;
            dy = actions[i].dy;
            cell = lw_map_get_cell_xy(map, from->x + dx, from->y + dy);
            if (!cell) continue;
        }
        if (lw_map_verify_los_with_ignored(map, cell, target, NULL, &from->id, 1)) {
            seen_dx[n] = (int8_t)dx;
            seen_dy[n++] = (int8_t)dy;
        }
    }
    return n;
}

static void find_sight(environment *env, LwEntity *actor, const uint8_t *legal)
{
    env->n_sight = sight_in(env->vec, &env->state, actor, legal, env->seen_dx, env->seen_dy);
}

/* Position of the lowest bit set. */
static int lowest_bit(uint64_t bits)
{
#if defined(__GNUC__)
    return __builtin_ctzll(bits);
#else
    int n = 0;
    while (!((bits >> n) & 1)) ++n;
    return n;
#endif
}

/* The legal actions, turned and in order. */
static int list_legal_in(const leekrl_vec *vec, int symmetry, const uint8_t *legal,
                         int16_t *list)
{
    const int16_t *turned = vec->turned[symmetry];
    uint64_t set[(MAX_ACTIONS + 63) / 64];
    size_t words = (vec->actions + 63) / 64, i, k;
    memset(set, 0, words * sizeof(*set));
    for (i = 0; i < vec->actions; i += 8) {
        uint64_t eight = 0;
        size_t end = vec->actions - i < 8 ? vec->actions : i + 8;
        memcpy(&eight, legal + i, end - i);
        for (k = i; eight && k < end; ++k)
            if (legal[k]) set[turned[k] >> 6] |= UINT64_C(1) << (turned[k] & 63);
    }
    k = 0;
    for (i = 0; i < words; ++i)
        for (; set[i]; set[i] &= set[i] - 1)
            list[k++] = (int16_t)(i * 64 + (size_t)lowest_bit(set[i]));
    return (int)k;
}

static void list_legal(environment *env, const uint8_t *legal)
{
    env->n_list = list_legal_in(env->vec, env->symmetry, legal, env->list);
}

/* Write everything the learner needs for the decision of actor. */
static int write_decision(environment *env, LwEntity *actor, const uint8_t *legal)
{
    leekrl_vec *vec = env->vec;
    const leekrl_vec_buffers *out = &vec->buffers;
    size_t index = (size_t)env->index;
    float *parts = out->rewards + index * LEEKRL_REWARD_PARTS;
    int team = lw_entity_get_team(actor);
    leekrl_observation observation = {0};
    char detail[128];
    env->symmetry = 0;
    if (vec->options.face_enemy) {
        const LwEntity *enemy = leek_of(env, 1 - team);
        if (!enemy || !enemy->cell || !actor->cell) return fail(env, "no enemy to face", NULL);
        env->symmetry = leekrl_symmetry_facing(enemy->cell->x - actor->cell->x,
                                               enemy->cell->y - actor->cell->y);
    }
    observation.floats = out->floats + index * vec->floats;
    observation.map = out->map ? out->map + index * LEEKRL_OBS_MAP_CELLS : NULL;
    observation.held = env->held;
    if (!leekrl_observe(vec->observer, &env->fight, actor, env->symmetry, &env->obstacles,
                        &observation, detail, sizeof(detail)))
        return fail(env, "cannot observe", detail);
    env->n_held = observation.held_count;
    if (vec->options.sight) {
        int k;
        for (k = 0; k < env->n_sight; ++k) {
            int dx = env->seen_dx[k], dy = env->seen_dy[k];
            leekrl_turn(env->symmetry, &dx, &dy);
            env->sight[k] = (int16_t)leekrl_obs_map_index(dx, dy);
        }
    }
    out->place[index] = (int16_t)observation.place;
    out->symmetry[index] = (uint8_t)env->symmetry;
    list_legal(env, legal);
    leekrl_reward_step(&env->rewards, &vec->options.rewards, &env->fight, team, parts);
    out->team[index] = (uint8_t)team;
    out->first[index] = env->decisions[team] == 0;
    /* What happened before its first decision rewards no decision. */
    if (out->first[index]) memset(parts, 0, LEEKRL_REWARD_PARTS * sizeof(*parts));
    ++env->decisions[team];
    return 1;
}

/* Play until a decision is needed, starting new fights as needed. */
static int advance(environment *env)
{
    leekrl_vec *vec = env->vec;
    uint8_t *legal = thread_mask;
    int restarts = 0;
    for (;;) {
        LwEntity *actor = lw_fight_step_current(&env->fight);
        if (env->recorded) leekrl_record_drain(&env->record, &env->state);
        if (actor) {
            if (!lw_entity_is_dead(actor) && !lw_state_is_finished(&env->state)) {
                leekrl_action_status status = leekrl_action_catalog_trimmed_mask(
                    vec->catalog, &env->fight, actor, vec->options.trim, legal);
                if (status != LEEKRL_ACTION_OK) {
                    char detail[320];
                    int fatal = lw_state_get_fatal_error(&env->state);
                    snprintf(detail, sizeof(detail), "%s (actions.c:%d)%s%s",
                             leekrl_action_status_string(status),
                             leekrl_action_engine_error_line(), fatal ? ", " : "",
                             fatal ? lw_state_get_fatal_error_message(&env->state) : "");
                    return fail(env, "cannot compute the mask", detail);
                }
                if (vec->options.sight) find_sight(env, actor, legal);
                if (env->moved == actor)
                    memset(legal + 1, 0, LEEKRL_MOVE_ACTION_COUNT);
                equip_when_nothing_else(vec, legal);
                if (!vec->options.skip_forced || !only_end_turn(legal, vec->actions))
                    return write_decision(env, actor, legal);
            }
            env->moved = NULL;
            if (lw_fight_step_end_turn(&env->fight))
                return fail(env, "cannot end the turn",
                            lw_state_get_fatal_error_message(&env->state));
        } else if (lw_fight_step_is_over(&env->fight)) {
            /* A fight where nobody could decide anything is only replaced. */
            if ((env->decisions[0] || env->decisions[1]) && !finish_fight(env)) return 0;
            if (++restarts > MAX_RESTARTS) return fail(env, "fights without any decision", NULL);
            if (!start_fight(env)) return 0;
        } else if (lw_fight_step_begin_turn(&env->fight, &actor)) {
            return fail(env, "cannot begin a turn",
                        lw_state_get_fatal_error_message(&env->state));
        }
    }
}

static void reset_task(void *context, int index)
{
    leekrl_vec *vec = context;
    environment *env = vec->envs[index];
    uint64_t seed = vec->options.seed;
    stop_fight(env);
    env->error[0] = 0;
    env->report = 0;
    vec->buffers.done[index] = 0;
    /* Unrelated streams for each environment. */
    env->rng = draw(&seed) ^ ((uint64_t)(vec->options.paired ? index / 2 : index) + 1) *
                             UINT64_C(0xD6E8FEB86659FD93);
    (void)draw(&env->rng);
    if (start_fight(env)) advance(env);
}

static int is_legal(const environment *env, int32_t action)
{
    int low = 0, high = env->n_list;
    while (low < high) {
        int middle = low + (high - low) / 2;
        if (env->list[middle] < action) low = middle + 1;
        else high = middle;
    }
    return low < env->n_list && env->list[low] == action;
}

/* Equipping a weapon is only worth it as the last action of a turn: anything else would
 * do as well before it, a weapon cast would equip by itself. It ends the turn. */
static int ends_turn(const leekrl_action *action)
{
    return action->kind == LEEKRL_ACTION_END_TURN || action->kind == LEEKRL_ACTION_EQUIP;
}

static void step_task(void *context, int index)
{
    leekrl_vec *vec = context;
    environment *env = vec->envs[index];
    int32_t chosen = vec->chosen[index];
    const leekrl_action *action;
    LwEntity *actor = lw_fight_step_current(&env->fight);
    leekrl_action_status status;
    int result, mp;
    vec->buffers.done[index] = 0;
    env->report = 0;
    if (chosen == LEEKRL_VEC_WAIT) return;
    if (!actor || !is_legal(env, chosen)) {
        char detail[32];
        snprintf(detail, sizeof(detail), "%d", (int)chosen);
        fail(env, "illegal action", detail);
        return;
    }
    action = leekrl_action_catalog_actions(vec->catalog) + vec->original[env->symmetry][chosen];
    env->moved = NULL;
    if (action->kind == LEEKRL_ACTION_MOVE && !vec->options.repeat_moves) {
        mp = lw_entity_get_mp(actor);
        if (mp <= LEEKRL_MAX_MOVE_DISTANCE && !path_matters(&env->state, actor, mp))
            env->moved = actor;
    }
    status = leekrl_action_execute(&env->fight, actor, action, &result);
    if (status != LEEKRL_ACTION_OK) {
        fail(env, leekrl_action_status_string(status),
             lw_state_get_fatal_error_message(&env->state));
        return;
    }
    if (action->kind != LEEKRL_ACTION_END_TURN)
        leekrl_reward_count_action(&env->rewards, lw_entity_get_team(actor));
    if (ends_turn(action) && lw_fight_step_end_turn(&env->fight)) {
        fail(env, "cannot end the turn", lw_state_get_fatal_error_message(&env->state));
        return;
    }
    advance(env);
}

/* ---- Branches: what follows a decision, on copies ------------------------------ */

typedef struct {
    LwState state;
    LwFight fight;
    LwEntity *moved;        /* has just moved, as env->moved */
    int8_t seen_dx[LEEKRL_VEC_MAX_SIGHT], seen_dy[LEEKRL_VEC_MAX_SIGHT];
    int n_seen;
} sandbox;

/* One per thread, kept: a fight is a few hundred kilobytes. */
static THREAD_LOCAL sandbox *thread_box;

typedef struct {
    int n;
    const int32_t *envs, *starts, *paths;
    const uint64_t *seeds;
    const leekrl_branch_buffers *out;
    char (*errors)[160];
} branch_call;

static int branch_fail(branch_call *call, int index, const char *message, const char *detail)
{
    snprintf(call->errors[index], sizeof(call->errors[index]), "%s%s%s", message,
             detail && *detail ? ": " : "", detail ? detail : "");
    call->out->status[index] = LEEKRL_BRANCH_FAILED;
    return 0;
}

/* Like advance, without starting fights: until a decision (1), or the end of the fight
 * (0); -1 on failure. legal: the mask of the decision. */
static int branch_advance(leekrl_vec *vec, sandbox *box, uint8_t *legal, LwEntity **actor_out,
                          const char **why)
{
    for (;;) {
        LwEntity *actor = lw_fight_step_current(&box->fight);
        if (actor) {
            if (!lw_entity_is_dead(actor) && !lw_state_is_finished(&box->state)) {
                leekrl_action_status status = leekrl_action_catalog_trimmed_mask(
                    vec->catalog, &box->fight, actor, vec->options.trim, legal);
                if (status != LEEKRL_ACTION_OK) {
                    *why = leekrl_action_status_string(status);
                    return -1;
                }
                box->n_seen = vec->options.sight
                    ? sight_in(vec, &box->state, actor, legal, box->seen_dx, box->seen_dy) : 0;
                if (box->moved == actor) memset(legal + 1, 0, LEEKRL_MOVE_ACTION_COUNT);
                equip_when_nothing_else(vec, legal);
                if (!vec->options.skip_forced || !only_end_turn(legal, vec->actions)) {
                    *actor_out = actor;
                    return 1;
                }
            }
            box->moved = NULL;
            if (lw_fight_step_end_turn(&box->fight)) {
                *why = "cannot end the turn";
                return -1;
            }
        } else if (lw_fight_step_is_over(&box->fight)) {
            return 0;
        } else if (lw_fight_step_begin_turn(&box->fight, &actor)) {
            *why = "cannot begin a turn";
            return -1;
        }
    }
}

/* Writes the decision of actor in a copy, as write_decision does, in slots of the
 * buffers. */
static int branch_write(leekrl_vec *vec, environment *env, sandbox *box, LwEntity *actor,
                        const uint8_t *legal, branch_call *call, int index)
{
    const leekrl_branch_buffers *out = call->out;
    leekrl_observation observation = {0};
    int team = lw_entity_get_team(actor), symmetry = 0, k;
    char detail[128];
    if (vec->options.face_enemy) {
        const LwEntity *enemy = leek_in(&box->state, 1 - team);
        if (!enemy || !enemy->cell || !actor->cell)
            return branch_fail(call, index, "no enemy to face", NULL);
        symmetry = leekrl_symmetry_facing(enemy->cell->x - actor->cell->x,
                                          enemy->cell->y - actor->cell->y);
    }
    observation.floats = out->floats + (size_t)index * vec->floats;
    observation.held = out->held + (size_t)index * LEEKRL_OBS_MAX_HELD;
    if (!leekrl_observe(vec->observer, &box->fight, actor, symmetry, &env->obstacles,
                        &observation, detail, sizeof(detail)))
        return branch_fail(call, index, "cannot observe", detail);
    out->held_counts[index] = observation.held_count;
    if (out->sight) {
        int16_t *sight = out->sight + (size_t)index * LEEKRL_VEC_MAX_SIGHT;
        for (k = 0; k < box->n_seen; ++k) {
            int dx = box->seen_dx[k], dy = box->seen_dy[k];
            leekrl_turn(symmetry, &dx, &dy);
            sight[k] = (int16_t)leekrl_obs_map_index(dx, dy);
        }
        out->sight_counts[index] = box->n_seen;
    }
    out->place[index] = (int16_t)observation.place;
    out->symmetry[index] = (uint8_t)symmetry;
    out->team[index] = (uint8_t)team;
    out->legal_counts[index] = list_legal_in(vec, symmetry, legal,
                                             out->legal + (size_t)index * vec->actions);
    return 1;
}

static void branch_task(void *context, int index)
{
    leekrl_vec *vec = context;
    branch_call *call = vec->branch;
    const leekrl_branch_buffers *out = call->out;
    const leekrl_action *actions = leekrl_action_catalog_actions(vec->catalog);
    environment *env;
    sandbox *box;
    uint8_t *legal = thread_mask;
    LwEntity *actor = NULL;
    const char *why = NULL;
    int k, found;
    out->status[index] = LEEKRL_BRANCH_DECISION;
    out->steps[index] = 0;
    out->winner[index] = -1;
    out->held_counts[index] = out->legal_counts[index] = 0;
    if (out->sight_counts) out->sight_counts[index] = 0;
    if (call->envs[index] < 0 || call->envs[index] >= vec->options.envs) {
        branch_fail(call, index, "no such environment", NULL);
        return;
    }
    env = vec->envs[call->envs[index]];
    if (env->error[0] || !lw_fight_step_current(&env->fight)) {
        branch_fail(call, index, "the environment waits for no decision", NULL);
        return;
    }
    if (!thread_box && !(thread_box = calloc(1, sizeof(*thread_box)))) {
        branch_fail(call, index, "out of memory", NULL);
        return;
    }
    box = thread_box;
    if (!lw_fight_step_clone(&box->fight, &box->state, &env->fight)) {
        branch_fail(call, index, "cannot copy the fight", NULL);
        return;
    }
    /* 0 keeps the fight's own random numbers. */
    if (call->seeds[index]) box->state.rng_n = call->seeds[index];
    box->moved = NULL;
    if (env->moved) {
        for (k = 0; k < box->state.n_entities; ++k)
            if (lw_entity_get_fid(box->state.m_entities[k]) == lw_entity_get_fid(env->moved))
                box->moved = box->state.m_entities[k];
    }
    for (k = call->starts[index];; ++k) {
        const leekrl_action *action;
        int32_t chosen;
        int result;
        found = branch_advance(vec, box, legal, &actor, &why);
        if (found <= 0 || k == call->starts[index + 1]) break;
        chosen = call->paths[k];
        if (chosen < 0 || (size_t)chosen >= vec->actions || !legal[chosen]) {
            /* Another draw of the dice made this path impossible from here on. */
            out->status[index] = LEEKRL_BRANCH_STOPPED;
            break;
        }
        action = &actions[chosen];
        box->moved = NULL;
        if (action->kind == LEEKRL_ACTION_MOVE && !vec->options.repeat_moves) {
            int mp = lw_entity_get_mp(actor);
            if (mp <= LEEKRL_MAX_MOVE_DISTANCE && !path_matters(&box->state, actor, mp))
                box->moved = actor;
        }
        if (leekrl_action_execute(&box->fight, actor, action, &result) != LEEKRL_ACTION_OK) {
            branch_fail(call, index, "cannot play an action of the path",
                        lw_state_get_fatal_error_message(&box->state));
            lw_state_dispose(&box->state);
            return;
        }
        if (ends_turn(action) && lw_fight_step_end_turn(&box->fight)) {
            branch_fail(call, index, "cannot end the turn", NULL);
            lw_state_dispose(&box->state);
            return;
        }
        ++out->steps[index];
    }
    if (found < 0) {
        branch_fail(call, index, "cannot play the path", why);
    } else if (found == 0) {
        out->status[index] = LEEKRL_BRANCH_OVER;
        if (lw_fight_step_finish(&box->fight, 0))
            branch_fail(call, index, "cannot finish the fight", NULL);
        else
            out->winner[index] = lw_fight_get_winner(&box->fight);
    } else {
        branch_write(vec, env, box, actor, legal, call, index);
    }
    lw_state_dispose(&box->state);
}

int leekrl_vec_branch(leekrl_vec *vec, int n, const int32_t *envs, const int32_t *starts,
                      const int32_t *paths, const uint64_t *seeds,
                      const leekrl_branch_buffers *out)
{
    branch_call call;
    int16_t *legal, *held, *sight;
    int i;
    if (!vec || n < 0 || !envs || !starts || !seeds || !out || !out->floats || !out->legal ||
        !out->legal_counts || !out->held || !out->held_counts || !out->place ||
        !out->symmetry || !out->team || !out->status || !out->steps || !out->winner ||
        (n && !paths && starts[n] > 0) ||
        (vec->options.sight && (!out->sight || !out->sight_counts))) {
        if (vec) snprintf(vec->error, sizeof(vec->error), "invalid argument");
        return 0;
    }
    if (!vec->ready) {
        if (!vec->error[0]) snprintf(vec->error, sizeof(vec->error), "not reset");
        return 0;
    }
    call.n = n;
    call.envs = envs;
    call.starts = starts;
    call.paths = paths;
    call.seeds = seeds;
    call.out = out;
    call.errors = calloc(n ? (size_t)n : 1, sizeof(*call.errors));
    if (!call.errors) {
        snprintf(vec->error, sizeof(vec->error), "out of memory");
        return 0;
    }
    vec->branch = &call;
    leekrl_threads_run(vec->threads, branch_task, vec, n);
    vec->branch = NULL;
    for (i = 0; i < n; ++i)
        if (out->status[i] == LEEKRL_BRANCH_FAILED) {
            snprintf(vec->error, sizeof(vec->error), "branch %d: %s", i, call.errors[i]);
            free(call.errors);
            return 0;
        }
    free(call.errors);
    /* The lists one after the other, as for steps. */
    legal = out->legal;
    held = out->held;
    sight = out->sight;
    for (i = 0; i < n; ++i) {
        memmove(legal, out->legal + (size_t)i * vec->actions,
                (size_t)out->legal_counts[i] * sizeof(*legal));
        legal += out->legal_counts[i];
        memmove(held, out->held + (size_t)i * LEEKRL_OBS_MAX_HELD,
                (size_t)out->held_counts[i] * sizeof(*held));
        held += out->held_counts[i];
        if (sight) {
            memmove(sight, out->sight + (size_t)i * LEEKRL_VEC_MAX_SIGHT,
                    (size_t)out->sight_counts[i] * sizeof(*sight));
            sight += out->sight_counts[i];
        }
    }
    return 1;
}

int leekrl_vec_original_action(const leekrl_vec *vec, int symmetry, int turned)
{
    if (!vec || symmetry < 0 || symmetry >= LEEKRL_SYMMETRIES || turned < 0 ||
        (size_t)turned >= vec->actions) return -1;
    return vec->original[symmetry][turned];
}

/* ---- Classic AIs ---------------------------------------------------------- */

static void scripted_task(void *context, int index)
{
    leekrl_vec *vec = context;
    environment *env = vec->envs[index];
    LwEntity *actor = lw_fight_step_current(&env->fight);
    int16_t legal[MAX_ACTIONS];
    char detail[128];
    uint64_t seed;
    long chosen;
    int k;
    if (!vec->scripted_rows[index] || env->error[0]) return;
    if (!actor) {
        fail(env, "no decision for the classic AI", NULL);
        return;
    }
    for (k = 0; k < env->n_list; ++k) legal[k] = vec->original[env->symmetry][env->list[k]];
    /* Random numbers of the copies: drawn from the fight and the number of decisions. */
    seed = (uint64_t)env->fight_seed * UINT64_C(0x100000001B3) +
           (uint64_t)(env->decisions[0] + env->decisions[1]);
    chosen = leekrl_scripted_choose(vec->catalog, vec->scripted_level, &env->fight, actor, legal,
                                    env->n_list, draw(&seed),
                                    &env->scripted_memory[lw_entity_get_team(actor) & 1],
                                    detail, sizeof(detail));
    if (chosen < 0) {
        fail(env, "classic AI", detail);
        return;
    }
    vec->scripted_actions[index] = vec->turned[env->symmetry][chosen];
}

/* ---- Public functions -------------------------------------------------- */

static int run(leekrl_vec *vec, leekrl_task task)
{
    const leekrl_vec_buffers *out = &vec->buffers;
    int16_t *legal = out->legal, *held = out->held, *sight = out->sight;
    int i;
    leekrl_threads_run(vec->threads, task, vec, vec->options.envs);
    for (i = 0; i < vec->options.envs; ++i) {
        const environment *env = vec->envs[i];
        if (env->error[0]) {
            snprintf(vec->error, sizeof(vec->error), "%s", env->error);
            vec->ready = 0;
            return 0;
        }
        memcpy(legal, env->list, (size_t)env->n_list * sizeof(*legal));
        memcpy(held, env->held, (size_t)env->n_held * sizeof(*held));
        legal += out->legal_counts[i] = env->n_list;
        held += out->held_counts[i] = env->n_held;
        if (vec->options.sight) {
            memcpy(sight, env->sight, (size_t)env->n_sight * sizeof(*sight));
            sight += out->sight_counts[i] = env->n_sight;
        }
    }
    vec->ready = 1;
    return 1;
}

int leekrl_vec_reset(leekrl_vec *vec)
{
    if (!vec) return 0;
    vec->error[0] = 0;
    return run(vec, reset_task);
}

int leekrl_vec_step(leekrl_vec *vec, const int32_t *actions)
{
    if (!vec || !actions) return 0;
    if (!vec->ready) {
        if (!vec->error[0]) snprintf(vec->error, sizeof(vec->error), "not reset");
        return 0;
    }
    vec->chosen = actions;
    return run(vec, step_task);
}

const char *leekrl_vec_error(const leekrl_vec *vec) { return vec ? vec->error : ""; }

int leekrl_vec_scripted(leekrl_vec *vec, int level, const uint8_t *rows, int32_t *actions)
{
    int i;
    if (!vec || !rows || !actions || level < 1 || level > leekrl_scripted_count()) return 0;
    if (!vec->ready) {
        if (!vec->error[0]) snprintf(vec->error, sizeof(vec->error), "not reset");
        return 0;
    }
    vec->scripted_level = level;
    vec->scripted_rows = rows;
    vec->scripted_actions = actions;
    leekrl_threads_run(vec->threads, scripted_task, vec, vec->options.envs);
    for (i = 0; i < vec->options.envs; ++i)
        if (vec->envs[i]->error[0]) {
            snprintf(vec->error, sizeof(vec->error), "%s", vec->envs[i]->error);
            vec->ready = 0;
            return 0;
        }
    return 1;
}

int leekrl_vec_sides(leekrl_vec *vec, int index, int first, int second)
{
    if (!vec || index < 0 || index >= vec->options.envs || first < 0 || second < 0 ||
        first > vec->n_known || second > vec->n_known) return 0;
    vec->envs[index]->sides[0] = first;
    vec->envs[index]->sides[1] = second;
    return 1;
}

int leekrl_vec_record(leekrl_vec *vec, int index, int on)
{
    if (!vec || index < 0 || index >= vec->options.envs) return 0;
    vec->envs[index]->recording = on != 0;
    return 1;
}

int leekrl_vec_recorded_actions(const leekrl_vec *vec, int index)
{
    if (!vec || index < 0 || index >= vec->options.envs || !vec->envs[index]->recorded)
        return -1;
    return vec->envs[index]->record.n_actions;
}

const char *leekrl_vec_report(const leekrl_vec *vec, int index, int *complete)
{
    const environment *env;
    if (complete) *complete = 0;
    if (!vec || index < 0 || index >= vec->options.envs) return NULL;
    env = vec->envs[index];
    if (!env->report) return NULL;
    if (complete) *complete = env->report == 1;
    return env->record.report.data;
}
int leekrl_vec_report_seed(const leekrl_vec *vec, int index)
{
    if (!vec || index < 0 || index >= vec->options.envs || !vec->envs[index]->report) return -1;
    return vec->envs[index]->report_seed;
}

size_t leekrl_vec_actions(const leekrl_vec *vec) { return vec ? vec->actions : 0; }
size_t leekrl_vec_floats(const leekrl_vec *vec) { return vec ? vec->floats : 0; }

int leekrl_vec_sizes(size_t *actions, size_t *floats)
{
    leekrl_action_catalog *catalog = NULL;
    leekrl_observer *observer;
    size_t count;
    if (!actions || !floats ||
        leekrl_action_catalog_create_without(leekrl_solo_excluded_items,
                                             leekrl_solo_excluded_count, &catalog) !=
            LEEKRL_ACTION_OK) return 0;
    count = leekrl_action_catalog_count(catalog);
    observer = leekrl_observer_create(catalog);
    if (observer && leekrl_observer_weapons(observer)) {
        *actions = count;
        *floats = leekrl_observer_float_count(observer);
    } else {
        count = 0;
    }
    leekrl_observer_destroy(observer);
    leekrl_action_catalog_destroy(catalog);
    return count != 0;
}

int leekrl_vec_action_table(int32_t *table)
{
    leekrl_action_catalog *catalog = NULL;
    leekrl_observer *observer;
    const leekrl_action *actions;
    size_t i, n;
    if (!table || leekrl_action_catalog_create_without(leekrl_solo_excluded_items,
                                                       leekrl_solo_excluded_count, &catalog) !=
                      LEEKRL_ACTION_OK) return 0;
    observer = leekrl_observer_create(catalog);
    actions = leekrl_action_catalog_actions(catalog);
    n = observer ? leekrl_action_catalog_count(catalog) : 0;
    for (i = 0; i < n; ++i) {
        const leekrl_action *a = &actions[i];
        table[4 * i] = a->kind;
        table[4 * i + 1] = a->kind == LEEKRL_ACTION_WEAPON || a->kind == LEEKRL_ACTION_EQUIP
            ? leekrl_observer_weapon_index(observer, a->item_id)
            : a->kind == LEEKRL_ACTION_CHIP ? leekrl_observer_chip_index(observer, a->item_id) : -1;
        table[4 * i + 2] = a->dx;
        table[4 * i + 3] = a->dy;
    }
    leekrl_observer_destroy(observer);
    leekrl_action_catalog_destroy(catalog);
    return n != 0;
}

int leekrl_vec_items(int32_t *weapons, int32_t *chips)
{
    leekrl_action_catalog *catalog = NULL;
    leekrl_observer *observer;
    const leekrl_action *actions;
    size_t i, n;
    if (!weapons || !chips ||
        leekrl_action_catalog_create_without(leekrl_solo_excluded_items,
                                             leekrl_solo_excluded_count, &catalog) !=
            LEEKRL_ACTION_OK) return 0;
    observer = leekrl_observer_create(catalog);
    actions = leekrl_action_catalog_actions(catalog);
    n = observer ? leekrl_action_catalog_count(catalog) : 0;
    for (i = 0; i < n; ++i) {
        int id = actions[i].item_id;
        if (actions[i].kind == LEEKRL_ACTION_WEAPON)
            weapons[leekrl_observer_weapon_index(observer, id)] = id;
        else if (actions[i].kind == LEEKRL_ACTION_CHIP)
            chips[leekrl_observer_chip_index(observer, id)] = id;
    }
    leekrl_observer_destroy(observer);
    leekrl_action_catalog_destroy(catalog);
    return n != 0;
}

void leekrl_vec_layout(leekrl_vec_layout_info *layout)
{
    if (!layout) return;
    layout->map_cells = LEEKRL_OBS_MAP_CELLS;
    layout->max_held = LEEKRL_OBS_MAX_HELD;
    layout->max_sight = LEEKRL_VEC_MAX_SIGHT;
    layout->reward_parts = LEEKRL_REWARD_PARTS;
    layout->episode_size = LEEKRL_EPISODE_SIZE;
    layout->stats = LEEKRL_STAT_COUNT;
    layout->options_size = (int)sizeof(leekrl_vec_options);
    layout->buffers_size = (int)sizeof(leekrl_vec_buffers);
    layout->build_size = (int)sizeof(leekrl_build);
}

int leekrl_vec_add_build(leekrl_vec *vec, const leekrl_build *build, double weight,
                         char *error, size_t error_size)
{
    leekrl_build *known;
    double *weights;
    if (error && error_size) error[0] = 0;
    if (!vec || !build || !isfinite(weight) || weight <= 0) {
        if (error && error_size) snprintf(error, error_size, "invalid argument");
        return 0;
    }
    if (!leekrl_build_validate(vec->pool, build, error, error_size)) return 0;
    known = realloc(vec->known, (size_t)(vec->n_known + 1) * sizeof(*known));
    if (known) vec->known = known;
    weights = realloc(vec->weights, (size_t)(vec->n_known + 1) * sizeof(*weights));
    if (weights) vec->weights = weights;
    if (!known || !weights) {
        if (error && error_size) snprintf(error, error_size, "out of memory");
        return 0;
    }
    vec->known[vec->n_known] = *build;
    vec->weights[vec->n_known++] = weight;
    vec->total_weight += weight;
    return 1;
}

static int creation_error(leekrl_vec *vec, char *error, size_t size, const char *message)
{
    if (error && size) snprintf(error, size, "%s", message);
    leekrl_vec_destroy(vec);
    return 0;
}

/* Tables of actions by symmetry. Destroys the vec on failure. */
static int turn_actions(leekrl_vec *vec, char *error, size_t error_size)
{
    const leekrl_action *actions = leekrl_action_catalog_actions(vec->catalog);
    int symmetry;
    size_t i;
    if (vec->actions > MAX_ACTIONS)
        return creation_error(vec, error, error_size, "too many actions");
    for (symmetry = 0; symmetry < LEEKRL_SYMMETRIES; ++symmetry) {
        vec->turned[symmetry] = malloc(vec->actions * sizeof(int16_t));
        vec->original[symmetry] = malloc(vec->actions * sizeof(int16_t));
        if (!vec->turned[symmetry] || !vec->original[symmetry])
            return creation_error(vec, error, error_size, "out of memory");
        for (i = 0; i < vec->actions; ++i) {
            leekrl_action turned = actions[i];
            size_t index;
            leekrl_turn(symmetry, &turned.dx, &turned.dy);
            index = leekrl_action_catalog_find(vec->catalog, &turned);
            if (index >= vec->actions)
                return creation_error(vec, error, error_size, "an action cannot be turned");
            vec->turned[symmetry][i] = (int16_t)index;
            vec->original[symmetry][index] = (int16_t)i;
        }
    }
    return 1;
}

leekrl_vec *leekrl_vec_create(const leekrl_vec_options *options,
                              const leekrl_vec_buffers *buffers, char *error,
                              size_t error_size)
{
    leekrl_vec *vec;
    int i;
    if (error && error_size) error[0] = 0;
    if (!options || !buffers || options->envs < 1 || options->envs > 1 << 20 ||
        options->threads < 1 || !(options->known_probability >= 0) ||
        options->known_probability > 1 || !(options->semi_random >= 0) ||
        options->semi_random > 1 || (unsigned)options->trim > LEEKRL_TRIM_HARMFUL ||
        !(options->mirror >= 0) || options->mirror > 1 ||
        !leekrl_reward_options_valid(&options->rewards) ||
        !buffers->floats || !buffers->legal || !buffers->legal_counts || !buffers->held ||
        !buffers->held_counts || !buffers->place || !buffers->symmetry || !buffers->rewards ||
        !buffers->team || !buffers->first || !buffers->done || !buffers->end_rewards ||
        !buffers->episode || (options->sight && (!buffers->sight || !buffers->sight_counts))) {
        creation_error(NULL, error, error_size, "invalid argument");
        return NULL;
    }
    vec = calloc(1, sizeof(*vec));
    if (!vec) {
        creation_error(NULL, error, error_size, "out of memory");
        return NULL;
    }
    vec->options = *options;
    vec->buffers = *buffers;
    /* Not safe to build on first use by several threads. */
    lw_area_build_masks();
    if (leekrl_action_catalog_create_without(leekrl_solo_excluded_items,
                                             leekrl_solo_excluded_count, &vec->catalog) !=
            LEEKRL_ACTION_OK ||
        !(vec->observer = leekrl_observer_create(vec->catalog)) ||
        !(vec->pool = leekrl_build_pool_create(vec->catalog))) {
        creation_error(vec, error, error_size, "item snapshot not registered");
        return NULL;
    }
    vec->actions = leekrl_action_catalog_count(vec->catalog);
    for (vec->equip = vec->actions; vec->equip > 0 &&
         leekrl_action_catalog_actions(vec->catalog)[vec->equip - 1].kind == LEEKRL_ACTION_EQUIP;)
        --vec->equip;
    vec->floats = leekrl_observer_float_count(vec->observer);
    if (!turn_actions(vec, error, error_size)) return NULL;
    vec->envs = calloc((size_t)options->envs, sizeof(*vec->envs));
    vec->threads = leekrl_threads_create(options->threads);
    if (!vec->envs || !vec->threads) {
        creation_error(vec, error, error_size, "out of memory");
        return NULL;
    }
    for (i = 0; i < options->envs; ++i) {
        environment *env = vec->envs[i] = calloc(1, sizeof(**vec->envs));
        if (env) env->list = malloc(vec->actions * sizeof(*env->list));
        if (!env || !env->list) {
            creation_error(vec, error, error_size, "out of memory");
            return NULL;
        }
        env->vec = vec;
        env->index = i;
        lw_generator_init(&env->generator);
        lw_generator_set_plant_ai_dispatch(&env->generator, leekrl_plant_ai, NULL);
    }
    return vec;
}

void leekrl_vec_destroy(leekrl_vec *vec)
{
    int i;
    if (!vec) return;
    leekrl_threads_destroy(vec->threads);
    for (i = 0; vec->envs && i < vec->options.envs; ++i) {
        if (!vec->envs[i]) continue;
        stop_fight(vec->envs[i]);
        leekrl_record_free(&vec->envs[i]->record);
        free(vec->envs[i]->list);
        leekrl_scripted_forget(vec->envs[i]->scripted_memory[0]);
        leekrl_scripted_forget(vec->envs[i]->scripted_memory[1]);
        free(vec->envs[i]);
    }
    free(vec->envs);
    for (i = 0; i < LEEKRL_SYMMETRIES; ++i) {
        free(vec->turned[i]);
        free(vec->original[i]);
    }
    free(vec->known);
    free(vec->weights);
    leekrl_build_pool_destroy(vec->pool);
    leekrl_observer_destroy(vec->observer);
    leekrl_action_catalog_destroy(vec->catalog);
    free(vec);
}
