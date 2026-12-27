"""
XCS (accuracy-based Learning Classifier System) for binary classification.

Follows Butz & Wilson, "An Algorithmic Description of XCS", for the single-step
case with interval conditions (XCSR):

    for every training sample:
      1. [M]  match set: all rules whose condition matches the sample
              covering adds rules until BOTH actions are represented in [M]
      2. prediction array PA[a] = sum(p*F) / sum(F) over the rules advocating a
      3. choose an action (exploration: random action)
      4. reward = 1000 if the action equals the true label, else 0
      5. [A]  action set: rules of [M] advocating the chosen action -> update p, eps, F
      6. GA runs in [A] when the niche has not been visited for > THETA_GA steps
      7. delete rules while the population exceeds its size limit

Classification (exploit mode): action with the highest prediction-array value.
"""
import random
import numpy as np
from rule import Rule
from genetic_algorithm import tournament_selection, crossover

# --- hyper-parameters ---------------------------------------------------------
POPULATION_SIZE = 300     # maximum number of micro-classifiers
BETA            = 0.2     # learning rate (Widrow-Hoff)
ALPHA           = 0.1     # accuracy fall-off for inaccurate rules
EPSILON_0       = 100.0   # error below which a rule counts as fully accurate (payoff units).
                          # 10 % of the reward range: clinical labels are noisy, so a 1 % tolerance
                          # (=10) lets only tiny memorising rules count as "accurate".
NU              = 5       # accuracy power
THETA_GA        = 18      # GA runs when avg. time since the niche's last GA exceeds this
GA_SUBSUMPTION  = True    # let accurate general parents absorb their children
THETA_SUB       = 20      # min. experience for a rule to subsume
DELTA           = 0.1     # deletion: fitness threshold relative to population average
THETA_DEL       = 15      # deletion: min. experience before low fitness is penalised
MIN_EXPERIENCE  = 6       # min. experience for a rule to vote in predict()
REWARD          = 1000.0  # payoff for a correct classification
P_EXPLORE       = 1.0     # probability of choosing a RANDOM action while training
ACTIONS         = (0, 1)


class XCS:
    def __init__(self, num_features, population_size=POPULATION_SIZE):
        self.num_features    = num_features
        self.population_size = population_size
        self.population      = []
        self.time_step       = 0
        self.class_counts    = {a: 0 for a in ACTIONS}    # training labels seen (default class)
        self._cache_rules    = []                          # population snapshot for vectorised matching
        self._cache_lo       = np.empty((0, num_features))
        self._cache_hi       = np.empty((0, num_features))

    # ============================ matching (vectorised) =========================
    def _condition_arrays(self):
        """
        Lower/upper bounds of all rules as arrays (wildcard = -inf..+inf).
        Rebuilt only when the population list has changed (checked by identity),
        so it stays correct even if someone re-orders `self.population` in place.
        """
        pop, snap = self.population, self._cache_rules
        if len(pop) != len(snap) or any(a is not b for a, b in zip(pop, snap)):
            lo = np.full((len(pop), self.num_features), -np.inf)
            hi = np.full((len(pop), self.num_features),  np.inf)
            for i, r in enumerate(pop):
                for j, c in enumerate(r.condition):
                    if c is not None:
                        lo[i, j], hi[i, j] = c
            self._cache_rules, self._cache_lo, self._cache_hi = list(pop), lo, hi
        return self._cache_lo, self._cache_hi

    def _matching(self, sample):
        lo, hi = self._condition_arrays()
        if lo.shape[0] == 0:
            return []
        x = np.asarray(sample, dtype=float)
        mask = np.all((lo <= x) & (x <= hi), axis=1)
        return [self.population[i] for i in np.flatnonzero(mask)]

    # ================================ match set =================================
    def get_match_set(self, sample, cover=True):
        """
        [M]. With cover=True, covering creates a rule for every action that has no
        matching rule (theta_mna = number of actions), so that EVERY action can be
        evaluated for this sample. (Original: only when [M] was completely empty,
        and only for the true label.)
        """
        match_set = self._matching(sample)
        if cover:
            present = {r.action for r in match_set}
            for a in ACTIONS:
                if a not in present:
                    new_rule = Rule.covering_rule(sample, a, timestamp=self.time_step)
                    self.population.append(new_rule)
                    match_set.append(new_rule)
        return match_set

    # ============================ prediction array ==============================
    def get_prediction_array(self, match_set):
        """
        PA[a] = sum(prediction * fitness) / sum(fitness) over the rules advocating a.
        Actions without any rule are ABSENT from the result (not "payoff 0").
        """
        num, den = {}, {}
        for r in match_set:
            num[r.action] = num.get(r.action, 0.0) + r.prediction * r.fitness
            den[r.action] = den.get(r.action, 0.0) + r.fitness
        return {a: (num[a] / den[a] if den[a] > 0 else
                    sum(r.prediction for r in match_set if r.action == a) /
                    sum(1 for r in match_set if r.action == a))
                for a in num}

    def _default_class(self):
        """Most frequent class seen during training (used only when no rule can vote)."""
        return 1 if self.class_counts[1] > self.class_counts[0] else 0

    def _decide(self, pa):
        """Best action from a prediction array; None if undecidable."""
        if not pa:
            return None
        if len(pa) == 1:
            # payoffs are 0 / 1000 and complementary: a lone action with payoff < 500
            # is more likely wrong than right, so the other action wins
            (a, p), = pa.items()
            return a if p >= REWARD / 2 else 1 - a
        if pa[1] > pa[0]:
            return 1
        if pa[0] > pa[1]:
            return 0
        return None

    def prediction_details(self, sample):
        """(label, prediction array, number of voting rules) - used by the GUI."""
        rules = self._matching(sample)
        experienced = [r for r in rules if r.experience >= MIN_EXPERIENCE]
        if experienced:                       # reliable rules first
            rules = experienced
        pa = self.get_prediction_array(rules)
        label = self._decide(pa)
        if label is None:
            label = self._default_class()
        return label, pa, len(rules)

    def predict(self, sample):
        """
        Exploit mode: label with the highest prediction-array value, using only
        rules that MATCH the sample (the original fell back to non-matching rules
        when nothing matched; now the training-set majority class is used).
        """
        return self.prediction_details(sample)[0]

    # ================================== training ================================
    def train_on_sample(self, sample, true_label):
        """One XCS learning cycle on one labelled sample."""
        self.time_step += 1
        label = int(true_label)
        self.class_counts[label] += 1

        match_set = self.get_match_set(sample)
        pa = self.get_prediction_array(match_set)

        if random.random() < P_EXPLORE:
            action = random.choice(ACTIONS)                 # explore: every action gets evaluated
        else:
            action = max(pa, key=pa.get)                    # exploit

        reward = REWARD if action == label else 0.0
        action_set = [r for r in match_set if r.action == action]

        self._update_action_set(action_set, reward, label)
        self._run_ga(action_set, sample)
        self._enforce_population_limit()

    def _update_action_set(self, action_set, reward, label):
        """Update p, eps, as and F of every rule in [A] (Butz & Wilson, UPDATE SET)."""
        set_size = sum(r.numerosity for r in action_set)
        for r in action_set:
            r.experience += 1
            if r.action == label:
                r.correct_predictions += 1
            # moving-average-adjusted rate: plain average for the first 1/BETA updates
            rate = max(BETA, 1.0 / r.experience)
            # FIX: error is updated with the OLD prediction (original used the new one)
            r.error           += rate * (abs(reward - r.prediction) - r.error)
            r.prediction      += rate * (reward - r.prediction)
            r.action_set_size += rate * (set_size - r.action_set_size)

        # FIX: fitness is based on RELATIVE accuracy within the action set
        # (the original used absolute accuracy, so there was no competition in a niche)
        kappa = [1.0 if r.error < EPSILON_0 else ALPHA * (r.error / EPSILON_0) ** (-NU)
                 for r in action_set]
        total = sum(k * r.numerosity for k, r in zip(kappa, action_set))
        if total > 0:
            for k, r in zip(kappa, action_set):
                r.fitness += BETA * (k * r.numerosity / total - r.fitness)

    # ===================================== GA ===================================
    def _run_ga(self, action_set, sample):
        if not action_set:
            return
        n_total = sum(r.numerosity for r in action_set)
        avg_ts  = sum(r.timestamp * r.numerosity for r in action_set) / n_total
        # FIX: uses the time of the niche's last GA (timestamp), not the mean experience
        if self.time_step - avg_ts <= THETA_GA:
            return
        for r in action_set:
            r.timestamp = self.time_step

        p1 = tournament_selection(action_set)
        p2 = tournament_selection(action_set)
        child = crossover(p1, p2, sample)
        child.timestamp = self.time_step

        if GA_SUBSUMPTION:
            subsumer = self._find_subsumer(child, p1, p2)
            if subsumer is not None:
                subsumer.numerosity += 1       # FIX: absorb the child; do NOT insert it again
                return
        self.population.append(child)

    def _find_subsumer(self, child, p1, p2):
        """A parent may absorb the child if it is experienced, accurate, and more general."""
        for parent in (p1, p2):
            if (parent.experience > THETA_SUB and parent.error < EPSILON_0 and
                    parent.action == child.action and self._subsumes(parent, child)):
                return parent
        return None

    @staticmethod
    def _subsumes(general, specific):
        """True if every interval of `general` contains the one of `specific`."""
        for gc, sc in zip(general.condition, specific.condition):
            if gc is None:
                continue
            if sc is None:
                return False
            if gc[0] > sc[0] or gc[1] < sc[1]:
                return False
        return True

    # ================================= deletion =================================
    def _enforce_population_limit(self):
        """FIX: delete until the limit is met (the original removed at most one unit
        per call while subsumption kept adding more, so the population exploded)."""
        while sum(r.numerosity for r in self.population) > self.population_size:
            self._delete_one()

    def _delete_one(self):
        """Roulette-wheel deletion of one micro-classifier (Butz & Wilson, DELETE)."""
        total_n  = sum(r.numerosity for r in self.population)
        avg_fit  = sum(r.fitness for r in self.population) / total_n   # per micro-classifier
        votes = []
        for r in self.population:
            v = r.action_set_size * r.numerosity          # balances niche sizes
            if r.experience > THETA_DEL and r.fitness / r.numerosity < DELTA * avg_fit:
                v *= avg_fit / (r.fitness / r.numerosity + 1e-12)
            votes.append(v)

        pick, cum = random.uniform(0, sum(votes)), 0.0
        for i, v in enumerate(votes):
            cum += v
            if cum >= pick:
                break
        victim = self.population[i]
        if victim.numerosity > 1:
            victim.numerosity -= 1
        else:
            self.population.pop(i)

    # ================================ utilities =================================
    def evaluate(self, X, y):
        correct = sum(1 for s, lbl in zip(X, y) if self.predict(s) == int(lbl))
        return correct / len(y)

    def micro_size(self):
        """Population size counted in micro-classifiers (sum of numerosities)."""
        return sum(r.numerosity for r in self.population)

    def reset(self):
        self.__init__(self.num_features, self.population_size)
