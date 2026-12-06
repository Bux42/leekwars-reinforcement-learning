/*
 * scripted.h -- classic fighting AIs, to measure agents against: never to train them.
 *
 * They live in the leekwars-algos-c submodule (lwalgos/algos.h), numbered from 1: level 1
 * and level 2 first, then the others. See its README for what each one does.
 */
#ifndef LEEKRL_SCRIPTED_H
#define LEEKRL_SCRIPTED_H

#include <stddef.h>
#include <stdint.h>

#include "leekrl/actions.h"

struct LwFight;
struct LwEntity;

/* Number of classic AIs, and the name of each, from 1; NULL past the last. */
int leekrl_scripted_count(void);
const char *leekrl_scripted_name(int level);

/* A classic AI with other settings, as base{key=value,...}: see lwalgos/algos.h. Its number,
 * or 0 with the error filled. */
int leekrl_scripted_define(const char *name, char *error, size_t error_size);

/*
 * The choice of the AI of a level for actor, among legal actions given as indices in the
 * catalog (not turned), the end of turn among them. seed draws the random numbers of the
 * copies. memory: where the AI keeps what it worked out between decisions of a team (NULL to
 * keep nothing), released with leekrl_scripted_forget. Returns the index of the action
 * chosen, or -1 on failure (out of memory, engine error), with error filled.
 */
long leekrl_scripted_choose(const leekrl_action_catalog *catalog, int level,
                            struct LwFight *fight, struct LwEntity *actor,
                            const int16_t *legal, int n_legal, uint64_t seed,
                            void **memory, char *error, size_t error_size);
void leekrl_scripted_forget(void *memory);

#endif
