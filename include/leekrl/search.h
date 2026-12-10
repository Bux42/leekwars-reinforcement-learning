/*
 * search.h -- trees of searches guided by a network, for many fights at once (see
 * python/leekrl/search.py for the search itself).
 *
 * A tree per fight. A node is a decision: the team deciding, the network's value for team
 * 0, and an edge per legal action with its prior. Going down, at each node, the edge with
 * the best
 *
 *     mean / span + sqrt(visits of the node + 1) x c x prior / (1 + visits of the edge)
 *
 * is taken, mean being the edge's mean value for the team deciding there (the node's own
 * value minus fpu while unvisited) and span the range of the values met in the tree; the
 * first one on ties. Values come back for team 0, and count for each team with their sign.
 */
#ifndef LEEKRL_SEARCH_H
#define LEEKRL_SEARCH_H

#include <stdint.h>

typedef struct leekrl_search leekrl_search;

leekrl_search *leekrl_search_create(void);
void leekrl_search_destroy(leekrl_search *search);

/*
 * New trees, one per root: teams[i] decides at root i, with values[i] for team 0, and
 * counts[i] legal actions, given one root after the other in actions (any int32 the
 * caller chooses, such as catalog indices) with their priors. 0 if out of memory.
 */
int leekrl_search_start(leekrl_search *search, int trees, double c, double fpu,
                        const int32_t *teams, const double *values, const int32_t *counts,
                        const int32_t *actions, const float *priors);

/*
 * Goes down every tree to an edge that leads nowhere yet. Writes the actions of the paths
 * one tree after the other, tree i in paths[starts[i] .. starts[i + 1]). Returns the total
 * length, or -1 if more than capacity.
 */
int leekrl_search_select(leekrl_search *search, int32_t *starts, int32_t *paths,
                         int capacity);

/*
 * What the paths of the last selection led to: for tree i, if grow[i], a new decision at
 * the end of its path (team, its legal actions and their priors, given one tree after the
 * other for the trees that grow); in any case, values[i] for team 0, added along the path.
 * 0 if out of memory.
 */
int leekrl_search_update(leekrl_search *search, const uint8_t *grow, const int32_t *teams,
                         const double *values, const int32_t *counts, const int32_t *actions,
                         const float *priors);

/* For each tree, the action of the most visited edge of its root, the likeliest on ties. */
void leekrl_search_best(const leekrl_search *search, int32_t *actions);

/* The edges of the root of a tree: actions and visits. Returns their number, -1 if wrong. */
/* The edges of the root of a tree, in the order leekrl_search_root gives them: mean values
 * (for the team deciding at the root; unvisited: the root's own value - fpu) and priors.
 * Returns their number, -1 if wrong. */
int leekrl_search_root_stats(const leekrl_search *search, int tree, double *means,
                            float *priors, int capacity);

int leekrl_search_root(const leekrl_search *search, int tree, int32_t *actions,
                       int32_t *visits, int capacity);

#endif
