#ifndef LEEKRL_VEC_H
#define LEEKRL_VEC_H

#include "leekrl/actions.h"
#include "leekrl/build.h"
#include "leekrl/observation.h"
#include "leekrl/reward.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Many 1v1 fights played side by side, the agent controlling both teams. Needs
 * the item snapshot, registered before and unchanged meanwhile.
 *
 * At any time every environment waits for one decision of one entity. A step
 * executes one action per environment, then plays until the next decision. A
 * finished fight is replaced at once by a new one, with new builds, map and
 * starting positions.
 *
 * Both teams' decisions come interleaved. The learner keeps one trajectory per
 * environment and team: the reward of a step belongs to the previous decision
 * of the team that decides now, whichever of its entities took it.
 */
typedef struct {
    int envs;
    int threads;              /* the calling thread included */
    uint64_t seed;
    double known_probability; /* chance of a known build, for each side alone */
    double semi_random;       /* share of the other builds drawn semi-random, see build.h */
    int known_sides[2];       /* for each team, a known build + 1 that it always plays, or 0 */
    int skip_forced;          /* end turns that have no other legal action */
    leekrl_trim trim;         /* casts that are not legal actions */
    int face_enemy;           /* turn the world around the acting entity */
    int repeat_moves;         /* let an entity move again right after a move */
    int sight;                /* list the cells from which the enemy leek can be seen */
    leekrl_build_options builds;
    leekrl_reward_options rewards;
    int paired;               /* environments 2k and 2k + 1 start from the same seed: the same
                               * builds, map and random numbers, to compare players fairly */
    double mirror;            /* chance that a fight is a mirror: team 1 gets team 0's build
                               * (known or drawn), unless team 1's build is given */
} leekrl_vec_options;

/*
 * 1 env, 1 thread, seed 0, 10% of known builds, half of the others semi-random,
 * forced turns skipped, useless and harmful casts masked, the enemy faced, moves not
 * repeated.
 *
 * Facing the enemy: observations and actions are turned by the symmetry that brings
 * the enemy leek to 0 <= dy <= dx, see leekrl/symmetry.h. The game does not depend on
 * directions, so nothing is lost.
 *
 * Without repeated moves, an entity that has just moved must cast before moving again:
 * a single move reaches the same cells for as few MP. But it can after a move whose
 * path could have entered the zone of a plant it has not awakened, or made with more MP
 * than the longest move.
 *
 * Sight (off by default): the cells the acting entity could move to with its MP, its own
 * included, from which the enemy leek would be in its line of sight, once it has left its
 * cell. Range and the items' own rules are not taken into account.
 */
void leekrl_vec_options_init(leekrl_vec_options *options);

/* Figures of a finished fight. */
enum {
    LEEKRL_EPISODE_TURNS,
    LEEKRL_EPISODE_WINNER,      /* -1 for a draw, else the team */
    LEEKRL_EPISODE_DECISIONS,   /* 2 teams */
    LEEKRL_EPISODE_ACTIONS = LEEKRL_EPISODE_DECISIONS + 2, /* 2 teams, ends of turn excluded */
    LEEKRL_EPISODE_LIFE = LEEKRL_EPISODE_ACTIONS + 2,      /* 2 teams: final / starting life */
    LEEKRL_EPISODE_KNOWN = LEEKRL_EPISODE_LIFE + 2,        /* 2 teams: known build + 1, or 0 */
    LEEKRL_EPISODE_REDRAWN = LEEKRL_EPISODE_KNOWN + 2,     /* maps rejected before the fight */
    LEEKRL_EPISODE_SIZE
};

/*
 * Caller-owned outputs, valid until the next step. N environments.
 *
 * legal and held are lists of varying lengths: those of the first environment, then of
 * the next one, and so on without any gap. legal holds the legal actions, in order, and
 * at least the end of turn. held and place describe the map, see leekrl_observation.
 * sight holds, with the sight option, map indices as those of held (without category):
 * see leekrl_vec_options. Not needed without it.
 * map is optional. symmetry is how the world is turned.
 *
 * rewards holds the parts of the reward of the deciding team's previous decision, zeros
 * if first is set. When done is set, a fight ended during this step: end_rewards holds,
 * for both teams, the parts of the reward of their last decision (to ignore for a team
 * without any decision), and episode describes that fight. The other outputs are those
 * of the new fight.
 */
typedef struct {
    float *floats;         /* N x leekrl_vec_floats */
    int16_t *legal;        /* at most N x leekrl_vec_actions */
    int32_t *legal_counts; /* N */
    int16_t *held;         /* at most N x LEEKRL_OBS_MAX_HELD */
    int32_t *held_counts;  /* N */
    int16_t *sight;        /* at most N x LEEKRL_VEC_MAX_SIGHT, or NULL */
    int32_t *sight_counts; /* N, or NULL */
    int16_t *place;        /* N */
    uint8_t *symmetry;     /* N */
    uint8_t *map;          /* N x LEEKRL_OBS_MAP_CELLS, or NULL */
    float *rewards;        /* N x LEEKRL_REWARD_PARTS */
    uint8_t *team;         /* N: team that decides */
    uint8_t *first;        /* N: first decision of that team in this fight */
    uint8_t *done;         /* N */
    float *end_rewards;    /* N x 2 x LEEKRL_REWARD_PARTS */
    float *episode;        /* N x LEEKRL_EPISODE_SIZE */
} leekrl_vec_buffers;

/* Cells of a sight list: one per move, and the entity's own. */
#define LEEKRL_VEC_MAX_SIGHT (LEEKRL_MOVE_ACTION_COUNT + 1)

typedef struct leekrl_vec leekrl_vec;

/* NULL on failure, described in error. Fights start with leekrl_vec_reset. */
leekrl_vec *leekrl_vec_create(const leekrl_vec_options *options,
                              const leekrl_vec_buffers *buffers, char *error,
                              size_t error_size);
void leekrl_vec_destroy(leekrl_vec *vec);

size_t leekrl_vec_actions(const leekrl_vec *vec);
size_t leekrl_vec_floats(const leekrl_vec *vec);

/* Sizes without an environment. 0 if the item snapshot is not registered. */
int leekrl_vec_sizes(size_t *actions, size_t *floats);

/* Describe every action: kind, position of its item among the weapons or chips of
 * the observation (-1 for none), dx, dy. Holds 4 x actions values. Returns 1 or 0. */
int leekrl_vec_action_table(int32_t *table);

/* Item ids of the weapons and chips of the observation, in their order. The arrays
 * hold as many values as leekrl_vec_action_table has items. Returns 1 or 0. */
int leekrl_vec_items(int32_t *weapons, int32_t *chips);

/* Sizes a binding can compare with its own. */
typedef struct {
    int map_cells;
    int max_held;      /* LEEKRL_OBS_MAX_HELD */
    int max_sight;     /* LEEKRL_VEC_MAX_SIGHT */
    int reward_parts;
    int episode_size;
    int stats;
    int options_size;  /* sizeof leekrl_vec_options */
    int buffers_size;  /* sizeof leekrl_vec_buffers */
    int build_size;    /* sizeof leekrl_build */
} leekrl_vec_layout_info;

void leekrl_vec_layout(leekrl_vec_layout_info *layout);

/* Add a known build, checked with leekrl_build_validate. Before reset. */
int leekrl_vec_add_build(leekrl_vec *vec, const leekrl_build *build, double weight,
                         char *error, size_t error_size);

/* Start every fight again from the seed. done is not set. Returns 1, or 0 on
 * error: see leekrl_vec_error. */
int leekrl_vec_reset(leekrl_vec *vec);

/* Instead of an action: the environment waits, and only its done is cleared. */
#define LEEKRL_VEC_WAIT (-1)

/* actions holds one legal action per environment (turned like them), or
 * LEEKRL_VEC_WAIT. Returns 1, or 0 if any environment failed: the vec must then be reset
 * or destroyed. Results depend on the seed and the actions, never on the number of
 * threads. */
int leekrl_vec_step(leekrl_vec *vec, const int32_t *actions);
const char *leekrl_vec_error(const leekrl_vec *vec);

/*
 * Branches: what follows the pending decision of an environment, on copies of its fight,
 * for searches. The environment itself is left alone.
 *
 * Each branch copies the fight of an environment, draws random numbers of its own from its
 * seed (0 keeps the fight's), plays a path of actions given as indices in the action
 * catalog (not turned: symmetries change from one decision to the next), and plays on
 * until the next decision, as a step does. Then:
 *
 * - LEEKRL_BRANCH_DECISION: the decision is written as those of steps are: floats, legal
 *   and held lists (and sight, with the sight option), place, symmetry and team;
 * - LEEKRL_BRANCH_STOPPED: an action of the path was not legal there, other random
 *   numbers having led elsewhere: steps says how many were played, and the decision
 *   where it stopped is written;
 * - LEEKRL_BRANCH_OVER: the fight ended, winner holds the winning team or -1.
 *
 * Lists are one after the other, as for steps. The buffers hold N branches: floats
 * N x leekrl_vec_floats, legal N x leekrl_vec_actions, held N x LEEKRL_OBS_MAX_HELD,
 * sight N x LEEKRL_VEC_MAX_SIGHT, the others N.
 */
enum {
    LEEKRL_BRANCH_DECISION,
    LEEKRL_BRANCH_STOPPED,
    LEEKRL_BRANCH_OVER,
    LEEKRL_BRANCH_FAILED
};

typedef struct {
    float *floats;
    int16_t *legal;
    int32_t *legal_counts;
    int16_t *held;
    int32_t *held_counts;
    int16_t *sight;         /* or NULL without the sight option */
    int32_t *sight_counts;
    int16_t *place;
    uint8_t *symmetry;
    uint8_t *team;
    int32_t *status;
    int32_t *steps;
    int32_t *winner;
} leekrl_branch_buffers;

/* n branches: environment envs[i] plays paths[starts[i] .. starts[i + 1]), with
 * seeds[i]. 0 on failure, with the error of the vec. */
int leekrl_vec_branch(leekrl_vec *vec, int n, const int32_t *envs, const int32_t *starts,
                      const int32_t *paths, const uint64_t *seeds,
                      const leekrl_branch_buffers *out);

/* The catalog index of an action of a list, from its index once turned by symmetry; -1 if
 * wrong. */
int leekrl_vec_original_action(const leekrl_vec *vec, int symmetry, int turned);

/*
 * Decisions of a classic AI (see leekrl/scripted.h), by its number, for the
 * environments whose rows are set: written in actions, turned like the legal ones. The
 * others are left alone. Measures, never trains.
 */
int leekrl_vec_scripted(leekrl_vec *vec, int level, const uint8_t *rows, int32_t *actions);

/* The known builds (position + 1, or 0 to follow the options) that the teams of an
 * environment play in the fights that start from now on. 0 if wrong. */
int leekrl_vec_sides(leekrl_vec *vec, int index, int first, int second);

/* Records the fights that start in an environment from now on, or stops. Recorded
 * fights are a little slower. 0 if the index is wrong. */
int leekrl_vec_record(leekrl_vec *vec, int index, int on);

/* Actions recorded so far in the fight of an environment: the next ones are those of its
 * decision. -1 if not recorded. */
int leekrl_vec_recorded_actions(const leekrl_vec *vec, int index);

/* The report of the recorded fight of an environment that ended at the last reset or
 * step, where done: the "data" object of a Leek Wars fight, in JSON (see record.h).
 * NULL otherwise. complete is 0 if actions are missing. Valid until the next call. */
const char *leekrl_vec_report(const leekrl_vec *vec, int index, int *complete);

/* The generator's seed of the fight of that report (its scenario's seed: the same seed gives
 * the same fight on Leek Wars), or -1 if there is no report. */
int leekrl_vec_report_seed(const leekrl_vec *vec, int index);

#ifdef __cplusplus
}
#endif
#endif
