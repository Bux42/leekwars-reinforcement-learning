#include "leekrl/scripted.h"

#include <stdio.h>

#include "lw_entity.h"
#include "lw_fight.h"
#include "lwalgos/algos.h"

int leekrl_scripted_count(void) { return lwalgo_count(); }

const char *leekrl_scripted_name(int level) { return lwalgo_name(level); }

int leekrl_scripted_define(const char *name, char *error, size_t error_size)
{
    return lwalgo_define(name, error, error_size);
}

void leekrl_scripted_forget(void *memory) { lwalgo_forget(memory); }

long leekrl_scripted_choose(const leekrl_action_catalog *catalog, int level, LwFight *fight,
                            LwEntity *actor, const int16_t *legal, int n_legal, uint64_t seed,
                            void **memory, char *error, size_t error_size)
{
    lwalgo_decision decision;
    decision.catalog = catalog;
    decision.fight = fight;
    decision.actor = actor;
    decision.legal = legal;
    decision.n_legal = n_legal;
    decision.seed = seed;
    decision.error = error;
    decision.error_size = error_size;
    decision.memory = memory;
    if (level < 1 || level > lwalgo_count()) {
        if (error && error_size) snprintf(error, error_size, "invalid argument");
        return -1;
    }
    return lwalgo_choose(level, &decision);
}
