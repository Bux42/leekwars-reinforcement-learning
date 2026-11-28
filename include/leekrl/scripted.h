/*
 * scripted.h -- classic fighting AIs, to measure agents against: never to train them.
 *
 * They judge actions by playing them on copies of the fight, whose random numbers are
 * drawn anew: a copy shows what an action can do, not what the real draw would give. The
 * value of a situation, for a team: life and absolute shield of its entities, minus those
 * of the other team, a summon counting 0.3 times as much as a leek, and the death of a leek
 * a million.
 *
 * Level 1: the cast that raises the value most, if any; else a move that brings it
 * closer to the enemy leek; else the end of its turn.
 *
 * Level 2: the same casts. Without any, the move after which a cast would raise the value
 * most, among those from which the enemy leek is in sight; else, if it has cast this turn,
 * a move out of the enemy leek's sight, as close to it as possible; else like level 1.
 */
#ifndef LEEKRL_SCRIPTED_H
#define LEEKRL_SCRIPTED_H

#include <stddef.h>
#include <stdint.h>

#include "leekrl/actions.h"

struct LwFight;
struct LwEntity;

#define LEEKRL_SCRIPTED_LEVELS 2

/*
 * The choice of the AI of a level for actor, among legal actions given as indices in the
 * catalog (not turned), the end of turn among them. seed draws the random numbers of the
 * copies. Returns the index of the action chosen, or -1 on failure (out of memory, engine
 * error), with error filled.
 */
long leekrl_scripted_choose(const leekrl_action_catalog *catalog, int level,
                            struct LwFight *fight, struct LwEntity *actor,
                            const int16_t *legal, int n_legal, uint64_t seed,
                            char *error, size_t error_size);

#endif
