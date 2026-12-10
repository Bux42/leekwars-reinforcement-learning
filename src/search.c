#include "leekrl/search.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t first, count;   /* edges */
    int32_t total;          /* visits of all its edges */
    int8_t team;
} node;

typedef struct {
    int32_t action;
    int32_t visits;
    int32_t child;          /* node, or -1 */
    float bonus;            /* c x prior */
    float explore;          /* bonus / (1 + visits) */
    float prior;
    double sum;             /* of values, for the team deciding at the edge's node */
    double mean;            /* sum / visits; unvisited: the node's own value - fpu */
} edge;

typedef struct {
    int32_t root;
    double low, high;       /* values met, for team 0 */
    int32_t *path;          /* edges of the last selection */
    int32_t length, capacity;
} tree;

struct leekrl_search {
    node *nodes;
    edge *edges;
    tree *trees;
    int32_t n_nodes, n_edges, n_trees;
    int32_t nodes_capacity, edges_capacity, trees_capacity;
    double c, fpu;
};

leekrl_search *leekrl_search_create(void)
{
    return calloc(1, sizeof(leekrl_search));
}

void leekrl_search_destroy(leekrl_search *search)
{
    int i;
    if (!search) return;
    for (i = 0; i < search->trees_capacity; ++i) free(search->trees[i].path);
    free(search->trees);
    free(search->nodes);
    free(search->edges);
    free(search);
}

static int grow_array(void **array, int32_t *capacity, int32_t needed, size_t size)
{
    int32_t wanted = *capacity ? *capacity : 1024;
    void *bigger;
    if (needed <= *capacity) return 1;
    while (wanted < needed) wanted *= 2;
    bigger = realloc(*array, (size_t)wanted * size);
    if (!bigger) return 0;
    *array = bigger;
    *capacity = wanted;
    return 1;
}

/* A node with its edges; its index, or -1 if out of memory. */
static int32_t add_node(leekrl_search *search, int team, double value, int32_t count,
                        const int32_t *actions, const float *priors)
{
    double mine = team == 0 ? value : -value;
    int32_t index = search->n_nodes, k;
    node *n;
    if (!grow_array((void **)&search->nodes, &search->nodes_capacity, index + 1,
                    sizeof(node)) ||
        !grow_array((void **)&search->edges, &search->edges_capacity,
                    search->n_edges + count, sizeof(edge))) return -1;
    n = &search->nodes[index];
    n->first = search->n_edges;
    n->count = count;
    n->total = 0;
    n->team = (int8_t)team;
    for (k = 0; k < count; ++k) {
        edge *e = &search->edges[n->first + k];
        e->action = actions[k];
        e->visits = 0;
        e->child = -1;
        e->prior = priors[k];
        /* As numpy does it in float32. */
        e->bonus = (float)search->c * priors[k];
        e->explore = e->bonus;
        e->sum = 0;
        e->mean = mine - search->fpu;
    }
    search->n_edges += count;
    search->n_nodes += 1;
    return index;
}

int leekrl_search_start(leekrl_search *search, int trees, double c, double fpu,
                        const int32_t *teams, const double *values, const int32_t *counts,
                        const int32_t *actions, const float *priors)
{
    int i, offset = 0;
    if (!search || trees < 0) return 0;
    if (trees > search->trees_capacity) {
        tree *bigger = realloc(search->trees, (size_t)trees * sizeof(tree));
        if (!bigger) return 0;
        memset(bigger + search->trees_capacity, 0,
               (size_t)(trees - search->trees_capacity) * sizeof(tree));
        search->trees = bigger;
        search->trees_capacity = trees;
    }
    search->n_nodes = search->n_edges = 0;
    search->n_trees = trees;
    search->c = c;
    search->fpu = fpu;
    for (i = 0; i < trees; ++i) {
        tree *t = &search->trees[i];
        t->root = add_node(search, teams[i], values[i], counts[i], actions + offset,
                           priors + offset);
        if (t->root < 0) return 0;
        offset += counts[i];
        t->low = t->high = values[i];
        t->length = 0;
    }
    return 1;
}

static int push(tree *t, int32_t e)
{
    if (t->length == t->capacity) {
        int32_t wanted = t->capacity ? 2 * t->capacity : 16;
        int32_t *bigger = realloc(t->path, (size_t)wanted * sizeof(*bigger));
        if (!bigger) return 0;
        t->path = bigger;
        t->capacity = wanted;
    }
    t->path[t->length++] = e;
    return 1;
}

int leekrl_search_select(leekrl_search *search, int32_t *starts, int32_t *paths,
                         int capacity)
{
    int i, written = 0, k;
    if (!search) return -1;
    for (i = 0; i < search->n_trees; ++i) {
        tree *t = &search->trees[i];
        double span = t->high - t->low;
        double scale = span > 1e-9 ? 1.0 / span : 0.0;
        int32_t current = t->root;
        t->length = 0;
        starts[i] = written;
        for (;;) {
            const node *n = &search->nodes[current];
            const edge *edges = search->edges + n->first;
            /* The exploration term in float32, as numpy computes it from float32 priors. */
            float root = (float)sqrt((double)n->total + 1.0);
            double best = -INFINITY;
            int32_t chosen = 0;
            for (k = 0; k < n->count; ++k) {
                double score = edges[k].mean * scale + (double)(root * edges[k].explore);
                if (score > best) {
                    best = score;
                    chosen = k;
                }
            }
            if (!push(t, n->first + chosen)) return -1;
            if (written >= capacity) return -1;
            paths[written++] = edges[chosen].action;
            if (edges[chosen].child < 0) break;
            current = edges[chosen].child;
        }
    }
    starts[search->n_trees] = written;
    return written;
}

int leekrl_search_update(leekrl_search *search, const uint8_t *grow, const int32_t *teams,
                         const double *values, const int32_t *counts, const int32_t *actions,
                         const float *priors)
{
    int i, k, offset = 0;
    if (!search) return 0;
    for (i = 0; i < search->n_trees; ++i) {
        tree *t = &search->trees[i];
        double value = values[i];
        if (!t->length) continue;
        if (grow[i]) {
            int32_t child = add_node(search, teams[i], value, counts[i], actions + offset,
                                     priors + offset);
            if (child < 0) return 0;
            search->edges[t->path[t->length - 1]].child = child;
            offset += counts[i];
        }
        /* The edges of the path, from the root: each belongs to the node it leaves. */
        {
            int32_t current = t->root;
            for (k = 0; k < t->length; ++k) {
                node *n = &search->nodes[current];
                edge *e = &search->edges[t->path[k]];
                e->visits += 1;
                e->sum += n->team == 0 ? value : -value;
                e->mean = e->sum / e->visits;
                e->explore = (float)((double)e->bonus / (1.0 + e->visits));
                n->total += 1;
                current = e->child;
            }
        }
        if (value < t->low) t->low = value;
        if (value > t->high) t->high = value;
        t->length = 0;
    }
    return 1;
}

void leekrl_search_best(const leekrl_search *search, int32_t *actions)
{
    int i, k;
    for (i = 0; i < search->n_trees; ++i) {
        const node *n = &search->nodes[search->trees[i].root];
        const edge *edges = search->edges + n->first;
        int32_t best = 0;
        for (k = 1; k < n->count; ++k)
            if (edges[k].visits > edges[best].visits ||
                (edges[k].visits == edges[best].visits && edges[k].prior > edges[best].prior))
                best = k;
        actions[i] = edges[best].action;
    }
}

int leekrl_search_root_stats(const leekrl_search *search, int index, double *means,
                            float *priors, int capacity)
{
    const node *n;
    int k;
    if (!search || index < 0 || index >= search->n_trees) return -1;
    n = &search->nodes[search->trees[index].root];
    if (n->count > capacity) return -1;
    for (k = 0; k < n->count; ++k) {
        means[k] = search->edges[n->first + k].mean;
        priors[k] = search->edges[n->first + k].prior;
    }
    return n->count;
}

int leekrl_search_root(const leekrl_search *search, int index, int32_t *actions,
                       int32_t *visits, int capacity)
{
    const node *n;
    int k;
    if (!search || index < 0 || index >= search->n_trees) return -1;
    n = &search->nodes[search->trees[index].root];
    if (n->count > capacity) return -1;
    for (k = 0; k < n->count; ++k) {
        actions[k] = search->edges[n->first + k].action;
        visits[k] = search->edges[n->first + k].visits;
    }
    return n->count;
}
