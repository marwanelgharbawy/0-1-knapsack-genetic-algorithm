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


def initialize_population(size=POPULATION_SIZE, *, weights=Weight, capacity=CAPACITY):
    population = []
    while len(population) < size:
        chromosome = []
        for i in range(len(weights)):
            chromosome.append(random.randint(0, 1))
        if total_weight(chromosome, weights=weights) <= capacity:
            population.append(chromosome)
    return population


def tournament_selection(population, *, tournament_size=TOURNAMENT_SIZE, score=fitness):
    candidates = random.sample(population, tournament_size)
    return max(candidates, key=score)


def rank_selection(population, *, score=fitness):
    # Higher ranks get larger selection probabilities
    # Shuffle to break ties fairly
    ranked = population.copy()
    random.shuffle(ranked)
    ranked.sort(key=score)
    selection_weights = list(range(1, len(ranked) + 1))
    return random.choices(ranked, weights=selection_weights, k=1)[0]


def roulette_selection(population, *, score=fitness):
    selection_weights = []
    for chromosome in population:
        selection_weights.append(score(chromosome))
    if sum(selection_weights) == 0:
        return random.choice(population)
    return random.choices(population, weights=selection_weights, k=1)[0]


def one_point_crossover(parent1, parent2):
    # Midpoint 8 for a 17-item chromosome
    cut = len(parent1) // 2
    return parent1[:cut] + parent2[cut:]


def two_point_crossover(parent1, parent2):
    # Copy a half-length block from the second parent
    width = len(parent1) // 2
    start = random.randint(0, len(parent1) - width)
    end = start + width
    return parent1[:start] + parent2[start:end] + parent1[end:]


def bit_flip_mutation(child, *, mutation_rate=MUTATION_RATE):
    if random.random() < mutation_rate:
        position = random.randrange(len(child))
        child[position] = 1 - child[position]


def next_generation(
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
            child = parent1.copy()
        bit_flip_mutation(child, mutation_rate=mutation_rate)
        if total_weight(child, weights=weights) <= capacity:
            children.append(child)
        # else make another child
    return children


# run the GA with a selection callback that accepts a population
# for custom item values, bind the callback's scoring function to those values
def run_ga(
    select_parent,
    crossover,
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

    # initial generation
    population = initialize_population(population_size, weights=weights, capacity=capacity)
    best = max(population, key=score)
    history = [score(best)]
    # other generations
    for _ in range(generations):
        population = next_generation(
            population,
            select_parent,
            crossover,
            weights=weights,
            capacity=capacity,
            mutation_rate=mutation_rate,
            crossover_rate=crossover_rate,
        )
        generation_best = max(population, key=score)
        history.append(score(generation_best))
        if history[-1] > score(best):
            best = generation_best
    return best, history


def main():

    figure, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    scenario = 0
    # try possible combinations, pass crossover/selection methods to the run_ga() function
    for crossover in [one_point_crossover, two_point_crossover]:
        for selection in [rank_selection, roulette_selection, tournament_selection]:
            scenario += 1
            best_values = []
            histories = []
            
            # run each combination several times
            for run in range(RUNS):
                random.seed(SEED + run)
                best, history = run_ga(selection, crossover)
                best_values.append(fitness(best))
                histories.append(history)

            # Average the best chromosome in each generation across the 20 runs
            curve = []
            for generation in range(GENERATIONS + 1):
                values = []
                for history in histories:
                    values.append(history[generation])
                curve.append(mean(values))

            title = crossover.__name__.replace("_crossover", "").replace("_", "-")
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

