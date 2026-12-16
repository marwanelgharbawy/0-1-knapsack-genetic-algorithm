import random
import matplotlib.pyplot as plt
from pathlib import Path
from statistics import mean

# Item weights and values from Section 7 of Bin Owais et al. (2020)
Weight = [2, 3, 6, 7, 5, 9, 4, 5, 2, 3, 4, 1, 7, 8, 4, 5, 3]
Value = [6, 5, 8, 9, 6, 7, 3, 7, 4, 2, 5, 8, 3, 1, 5, 2, 8]

# Paper parameters
CAPACITY = 29
GENERATIONS = 50
POPULATION_SIZE = 8
MUTATION_RATE = 0.4
CROSSOVER_RATE = 0.8
RUNS = 20
TOURNAMENT_SIZE = 3
SEED = 42


def total_weight(chromosome, *, weights=Weight):
    weight = 0
    for i in range(len(chromosome)):
        if chromosome[i] == 1:
            weight += weights[i]
    return weight


def fitness(chromosome, *, values=Value):
    value = 0
    for i in range(len(chromosome)):
        if chromosome[i] == 1:
            value += values[i]
    return value

# Feasible-Solution Initialization as every chromosome in the initial population satisfies the capacity constraint
def initialize_population(size=POPULATION_SIZE, *, weights=Weight, capacity=CAPACITY):
    population = []
    while len(population) < size:
        chromosome = []
        for i in range(len(weights)):
            chromosome.append(random.randint(0, 1))
        if total_weight(chromosome, weights=weights) <= capacity: # checking the capacity constraint
            population.append(chromosome)
    return population


def tournament_selection(population, *, tournament_size=TOURNAMENT_SIZE, score=fitness):
    # Randomly select a subset of the population
    # The dominant one is chosen
    candidates = random.sample(population, tournament_size) # without replacement
    return max(candidates, key=score)


def rank_selection(population, *, score=fitness):
    # Higher ranks get larger selection probabilities rather than higher fitness scores
    # Shuffle to break ties fairly
    ranked = population.copy()
    random.shuffle(ranked)
    ranked.sort(key=score) # ascending order by default
    selection_weights = list(range(1, len(ranked) + 1))
    return random.choices(ranked, weights=selection_weights, k=1)[0] # with replacement


def roulette_selection(population, *, score=fitness):
    # Higher fitness scores get larger selection probabilities
    selection_weights = []
    for chromosome in population:
        selection_weights.append(score(chromosome))
    if sum(selection_weights) == 0: # if all chromosomes have zero fitness, select randomly
        return random.choice(population)
    return random.choices(population, weights=selection_weights, k=1)[0] # with replacement


def one_point_crossover(parent1, parent2):
    cut = random.randint(1, len(parent1) - 1) # cut point is randomly selected 

    child1 = parent1[:cut] + parent2[cut:]
    child2 = parent2[:cut] + parent1[cut:]
    return child1, child2


def two_point_crossover(parent1, parent2):
    point1, point2 = sorted(
        random.sample(range(1, len(parent1)), 2) # ensures that point1 comes before point2
    )

    child1 = (parent1[:point1] + parent2[point1:point2] + parent1[point2:])

    child2 = (parent2[:point1] + parent1[point1:point2]+ parent2[point2:])

    return child1, child2


def bit_flip_mutation(child, *, mutation_rate=MUTATION_RATE):
    if random.random() < mutation_rate:
        position = random.randrange(len(child))
        child[position] = 1 - child[position]


def generational_replacement(
    population,
    select_parent,
    crossover,
    *,
    weights=Weight,
    capacity=CAPACITY,
    mutation_rate=MUTATION_RATE,
    crossover_rate=CROSSOVER_RATE,
):
    children = []
    while len(children) < len(population):
        parent1 = select_parent(population)
        parent2 = select_parent(population)
        if random.random() < crossover_rate:
            child = crossover(parent1, parent2)
        else:
            child = [parent1.copy(), parent2.copy()]
        for child in child:
            bit_flip_mutation(child, mutation_rate=mutation_rate)
            if total_weight(child, weights=weights) <= capacity:
                children.append(child)
            if len(children) == len(population):
                break
        # else make another child
    return children

def elitist_replacement(
    population,
    select_parent,
    crossover,
    *,
    weights=Weight,
    capacity=CAPACITY,
    mutation_rate=MUTATION_RATE,
    crossover_rate=CROSSOVER_RATE,
):
    best_chromosome = max(population, key=fitness).copy()
    children = [best_chromosome]

    while len(children) < len(population):
        parent1 = select_parent(population)
        parent2 = select_parent(population)
        if random.random() < crossover_rate:
            child = crossover(parent1, parent2)
        else:
            child = [parent1.copy(), parent2.copy()]
        for child in child:
            bit_flip_mutation(child, mutation_rate=mutation_rate)
            if total_weight(child, weights=weights) <= capacity:
                children.append(child)
            if len(children) == len(population):
                break
        # else make another child
    return children


# run the GA with a selection callback that accepts a population
# for custom item values, bind the callback's scoring function to those values
def run_ga(
    selection,
    crossover,
    replacement,
    *,
    weights=Weight,
    values=Value,
    capacity=CAPACITY,
    generations=GENERATIONS,
    population_size=POPULATION_SIZE,
    mutation_rate=MUTATION_RATE,
    crossover_rate=CROSSOVER_RATE,
):
        
    def score(chromosome):
        return fitness(chromosome, values=values)
    
    # Bind the correct scoring function to the selection method
    def select_parent(population):
        return selection(population, score=score)

    # initial generation
    population = initialize_population(population_size, weights=weights, capacity=capacity)
    best = max(population, key=score)
    history = [score(best)]
    # other generations
    for _ in range(generations):
        population = replacement(
            population,
            select_parent,
            crossover,
            weights=weights,
            capacity=capacity,
            mutation_rate=mutation_rate,
            crossover_rate=crossover_rate,
        )
        generation_best = max(population, key=score)
        if score(generation_best) > score(best):
            best = generation_best.copy()
        history.append(score(generation_best))
        if history[-1] > score(best):
            best = generation_best
    return best, history


def main():

    figure, axes = plt.subplots(4, 3, figsize=(15, 12), sharex=True, sharey=True)
    scenario = 0
    # try possible combinations, pass crossover/selection methods to the run_ga() function
    for replacement in [generational_replacement, elitist_replacement]:
        for crossover in [one_point_crossover, two_point_crossover]:
            for selection in [rank_selection, roulette_selection, tournament_selection]:
                scenario += 1
                best_values = []
                histories = []
                
                # run each combination several times
                for run in range(RUNS):
                    random.seed(SEED + run)
                    best, history = run_ga(selection, crossover , replacement)
                    best_values.append(fitness(best))
                    histories.append(history)

                # Average the best chromosome in each generation across the 20 runs
                curve = []
                for generation in range(GENERATIONS + 1):
                    values = []
                    for history in histories:
                        values.append(history[generation])
                    curve.append(mean(values))

                title = replacement.__name__.replace("_replacement", "").replace("_", "-")
                title += " + " + crossover.__name__.replace("_crossover", "").replace("_", "-")
                title += " + " + selection.__name__.replace("_selection", "")
                print(f"{scenario}. {title}: best ever = {max(best_values)}, "
                      f"mean best ever = {mean(best_values):.2f}")
                ax = axes.flat[scenario - 1]
                ax.plot(curve)
                ax.set_title(f"{scenario}. {title}")
                ax.set_xlabel("Generation")
                ax.set_ylabel("Mean generation-best value")
                ax.grid(alpha=0.25)

    figure.tight_layout()
    output = Path(__file__).with_name("knapsack_convergence.png")
    figure.savefig(output, dpi=160)
    plt.close(figure)
    print(f"Convergence plot: {output.name}")


if __name__ == "__main__":
    main()

