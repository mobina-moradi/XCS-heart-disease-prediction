import random

TOURNAMENT_SIZE   = 5
CROSSOVER_PROB    = 0.8   # probability of crossover (otherwise: mutated copy of one parent)
FITNESS_REDUCTION = 0.1   # children start with 10 % of their parents' fitness


def tournament_selection(population):
    """Tournament selection: best fitness among k random candidates."""
    k = min(TOURNAMENT_SIZE, len(population))
    candidates = random.sample(population, k)
    return max(candidates, key=lambda r: r.fitness)


def crossover(p1, p2, sample):
    """
    Uniform crossover of the two parents' conditions, followed by niche-preserving
    mutation around `sample`.

    FIX: the child is always a NEW classifier (experience 0, numerosity 1,
    reduced fitness). The original "no-crossover" branch returned a full clone
    that kept the parent's experience, numerosity and fitness.
    """
    if random.random() > CROSSOVER_PROB:
        child = random.choice([p1, p2]).offspring(FITNESS_REDUCTION)
        child.mutate(sample)
        return child

    child = p1.offspring(1.0)
    child.condition = [c1 if random.random() < 0.5 else c2
                       for c1, c2 in zip(p1.condition, p2.condition)]

    # all rules of an action set share one action; kept for safety
    child.action = p1.action if p1.fitness >= p2.fitness else p2.action

    child.prediction      = (p1.prediction + p2.prediction) / 2
    child.error           = (p1.error + p2.error) / 2
    child.fitness         = (p1.fitness + p2.fitness) / 2 * FITNESS_REDUCTION
    child.action_set_size = (p1.action_set_size + p2.action_set_size) / 2

    child.mutate(sample)
    return child
