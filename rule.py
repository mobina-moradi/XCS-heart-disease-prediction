import random

# --- XCS rule constants -------------------------------------------------------
# COVERING_RADIUS and WILDCARD_PROB were raised from 0.16 / 0.33 after an inner
# 5-fold CV on the TRAINING split only (never the test split): with the old values a
# covering rule specified ~9 of 13 attributes within +-0.16, matched almost no unseen
# patient, and validation accuracy was ~0.74; with these values it is ~0.82.
COVERING_RADIUS = 0.5    # max half-width of an interval created by covering / specialising mutation
WILDCARD_PROB   = 0.5    # P#: probability that an attribute is '#' in a covering rule
MUTATION_RATE   = 0.05   # per-attribute mutation probability
MUTATION_SHIFT  = 0.10   # max change of an interval bound in a "creep" mutation
DONT_CARE       = '#'    # wildcard symbol (stored as None)


class Rule:
    """
    One XCS classifier: an interval condition + an action (0 = healthy, 1 = disease).
    condition: list with one (lower, upper) tuple, or None (= wildcard), per feature.

    Parameters (names follow Butz & Wilson):
        prediction       p    expected payoff
        error            eps  mean absolute error of the prediction
        fitness          F    RELATIVE accuracy inside the niches the rule belongs to
        experience       exp  number of updates
        timestamp        ts   last time the rule took part in a GA (NOT its experience!)
        action_set_size  as   running average size of the action sets it appeared in
        numerosity       n    number of micro-classifiers this macro-classifier stands for
    """

    def __init__(self, num_features):
        """Random rule (kept for completeness; XCS normally starts empty and uses covering)."""
        self.num_features = num_features
        self.condition = []
        for _ in range(num_features):
            if random.random() < WILDCARD_PROB:
                self.condition.append(None)
            else:
                c = random.random()
                r = random.uniform(0.1, 0.4)
                self.condition.append((max(0.0, c - r), min(1.0, c + r)))
        self.action = random.choice([0, 1])
        self._init_params()

    def _init_params(self):
        self.prediction          = 10.0
        self.error               = 0.0
        self.fitness             = 0.01
        self.experience          = 0
        self.numerosity          = 1
        self.correct_predictions = 0     # statistic for display only
        self.timestamp           = 0
        self.action_set_size     = 1.0

    # ---------------------------------------------------------------------------
    def matches(self, sample):
        """Does this rule's condition hold for the sample?"""
        for val, cond in zip(sample, self.condition):
            if cond is None:
                continue
            lo, hi = cond
            if val < lo or val > hi:
                return False
        return True

    def accuracy(self):
        if self.experience == 0:
            return 0.0
        return self.correct_predictions / self.experience

    def specificity(self):
        """Fraction of attributes that are not wildcards."""
        active = sum(1 for c in self.condition if c is not None)
        return active / self.num_features

    # ---------------------------------------------------------------------------
    def mutate(self, sample):
        """
        Niche-preserving mutation. For every attribute (prob. MUTATION_RATE):
          * wildcard  -> interval around the current sample value  (specialise)
          * interval  -> wildcard                                  (generalise)   50 %
          * interval  -> bounds shifted a little ("creep")                        50 %
            (the interval is kept so that it still contains the current sample,
             i.e. the child keeps matching the niche it was born in)
        Then, with prob. MUTATION_RATE the action is flipped.
        """
        for i in range(self.num_features):
            if random.random() >= MUTATION_RATE:
                continue
            v = sample[i]
            cond = self.condition[i]
            if cond is None:
                w = random.uniform(0.0, COVERING_RADIUS)
                self.condition[i] = (max(0.0, v - w), min(1.0, v + w))
            elif random.random() < 0.5:
                self.condition[i] = None
            else:
                lo = cond[0] + random.uniform(-MUTATION_SHIFT, MUTATION_SHIFT)
                hi = cond[1] + random.uniform(-MUTATION_SHIFT, MUTATION_SHIFT)
                lo, hi = max(0.0, min(lo, hi, v)), min(1.0, max(lo, hi, v))
                self.condition[i] = (lo, hi)
        if random.random() < MUTATION_RATE:
            self.action = 1 - self.action

    # ---------------------------------------------------------------------------
    @classmethod
    def covering_rule(cls, sample, action, timestamp=0):
        """
        Covering: a rule that matches `sample` and advocates `action`.
        Each attribute becomes '#' with probability WILDCARD_PROB, otherwise an interval
        of random half-width (<= COVERING_RADIUS) around the sample value.
        (The original made EVERY attribute specific, so a covering rule only ever
        matched near-copies of its own training sample.)
        """
        rule = cls.__new__(cls)
        rule.num_features = len(sample)
        rule.condition = []
        for v in sample:
            if random.random() < WILDCARD_PROB:
                rule.condition.append(None)
            else:
                lo = max(0.0, v - random.uniform(0.0, COVERING_RADIUS))
                hi = min(1.0, v + random.uniform(0.0, COVERING_RADIUS))
                rule.condition.append((lo, hi))
        rule.action = int(action)
        rule._init_params()
        rule.timestamp = timestamp
        return rule

    def clone(self):
        """Exact copy (all parameters). Use `offspring` for GA children."""
        r = Rule.__new__(Rule)
        r.num_features        = self.num_features
        r.condition           = list(self.condition)
        r.action              = self.action
        r.prediction          = self.prediction
        r.error               = self.error
        r.fitness             = self.fitness
        r.experience          = self.experience
        r.numerosity          = self.numerosity
        r.correct_predictions = self.correct_predictions
        r.timestamp           = self.timestamp
        r.action_set_size     = self.action_set_size
        return r

    def offspring(self, fitness_reduction):
        """
        A GA child: same condition/action/prediction/error as the parent, but it
        starts life as a NEW classifier (experience 0, numerosity 1, no correct
        predictions yet) with a reduced fitness until it proves itself.
        """
        c = self.clone()
        c.experience          = 0
        c.numerosity          = 1
        c.correct_predictions = 0
        c.fitness            *= fitness_reduction
        return c

    def __str__(self):
        return (f"action={self.action} fit={self.fitness:.4f} "
                f"pred={self.prediction:.1f} err={self.error:.1f} "
                f"exp={self.experience} acc={self.accuracy():.2%}")
