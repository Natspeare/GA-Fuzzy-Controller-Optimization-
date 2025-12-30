#!pip install EasyGA --no-deps
#!pip install scikit-fuzzy
from google.colab import drive
drive.mount('/content/drive')

import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import random
import EasyGA as eg
import os
import time

# ==========================================
# 1. Data Loading (Robust Version)
# ==========================================
def load_data(max_tip=30):
    # Check for Colab path, otherwise fall back to local
    train_path = 'drive/MyDrive/Colab Notebooks/tipper_train.csv'
    test_path = 'drive/MyDrive/Colab Notebooks/tipper_test.csv'

    if not os.path.exists(train_path):
        train_path = 'tipper_train.csv'
        test_path = 'tipper_test.csv'

    print(f"Loading data from: {train_path}")

    if not os.path.exists(train_path):
        print("Error: Dataset files not found.")
        return [], [], [], []

    training_data = pd.read_csv(train_path)
    testing_data = pd.read_csv(test_path)

    features = ["food temperature", "food flavor", "portion size",
                "attentiveness", "friendliness", "speed of service"]

    training_data[features] = training_data[features].clip(lower=0, upper=1)
    testing_data[features] = testing_data[features].clip(lower=0, upper=1)

    X_train = training_data[features].values
    y_train = training_data["tip"].values / max_tip

    X_test = testing_data[features].values
    y_test = testing_data["tip"].values / max_tip

    return (X_train, y_train, X_test, y_test)

# ==========================================
# 2. Gene Generation & Decoding
# ==========================================
GENE_COUNTER = 0

def gene_generation():
    global GENE_COUNTER

    gene_num = GENE_COUNTER % 27
    GENE_COUNTER += 1

    mf_type = gene_num % 3

    if mf_type == 0:
        peak = 0
        spread = np.random.uniform(0.25, 0.55)
        points = [0, 0, spread]

    elif mf_type == 1:
        peak = np.random.uniform(0.35, 0.65)
        spread = np.random.uniform(0.15, 0.35)
        points = [peak - spread, peak, peak + spread]

    else:
        peak = 1
        spread = np.random.uniform(0.25, 0.55)
        points = [1 - spread, 1, 1]

    return sorted([np.clip(p, 0, 1) for p in points])

def chromosome_to_params(chromosome):
    gene_source = getattr(chromosome, 'gene_list', chromosome)
    flat_genes = [val for gene in gene_source for val in gene.value]

    variables = [
        "temperature", "flavor", "size",
        "attentiveness", "friendliness", "speed",
        "food_quality", "service_quality",
        "tip"
    ]

    params = {}
    stride = 9

    for i, name in enumerate(variables):
        start = i * stride
        segment = flat_genes[start : start + stride]

        params[name] = {
            "poor":    segment[0:3],
            "average": segment[3:6],
            "good":    segment[6:9]
        }

    return params

# ==========================================
# 3. Fuzzy System Definition
# ==========================================
def define_rules(temperature, flavor, size,
                 attentiveness, friendliness, speed,
                 food_quality, service_quality,
                 food_quality_in, service_quality_in, tip):

    food_rules = [
        ctrl.Rule(flavor['poor'], food_quality['poor']),
        ctrl.Rule(temperature['poor'] & flavor['good'], food_quality['average']),
        ctrl.Rule(size['good'] & flavor['average'], food_quality['average']),
        ctrl.Rule(temperature['good'] & flavor['good'] & size['good'], food_quality['good']),
        ctrl.Rule(temperature['average'] & flavor['average'], food_quality['average']),
        ctrl.Rule(size['poor'] & flavor['good'] & temperature['good'], food_quality['good']),
    ]

    service_rules = [
        ctrl.Rule(speed['good'] & friendliness['poor'], service_quality['poor']),
        ctrl.Rule(speed['poor'] & friendliness['good'] & attentiveness['good'], service_quality['good']),
        ctrl.Rule(speed['good'] & attentiveness['poor'], service_quality['poor']),
        ctrl.Rule(speed['average'] & friendliness['average'], service_quality['average']),
        ctrl.Rule(friendliness['poor'] & speed['poor'], service_quality['poor']),
        ctrl.Rule(friendliness['good'] & speed['good'] & attentiveness['good'], service_quality['good']),
    ]

    tip_rules = [
        ctrl.Rule(food_quality_in['poor'] & service_quality_in['good'], tip['good']),
        ctrl.Rule(food_quality_in['good'] & service_quality_in['poor'], tip['poor']),
        ctrl.Rule(food_quality_in['average'] & service_quality_in['average'], tip['average']),
        ctrl.Rule(food_quality_in['good'] & service_quality_in['good'], tip['good']),
        ctrl.Rule(food_quality_in['poor'] & service_quality_in['poor'], tip['poor']),
        ctrl.Rule(food_quality_in['good'] & service_quality_in['average'], tip['average']),
        ctrl.Rule(food_quality_in['average'] & service_quality_in['good'], tip['good']),
    ]

    return (food_rules, service_rules, tip_rules)

def setup_fuzzy_system(params):
    # -- Antecedents (Inputs) --
    temperature = ctrl.Antecedent(np.linspace(0, 1, 101), 'temperature')
    flavor = ctrl.Antecedent(np.linspace(0, 1, 101), 'flavor')
    size = ctrl.Antecedent(np.linspace(0, 1, 101), 'size')
    attentiveness = ctrl.Antecedent(np.linspace(0, 1, 101), 'attentiveness')
    friendliness = ctrl.Antecedent(np.linspace(0, 1, 101), 'friendliness')
    speed = ctrl.Antecedent(np.linspace(0, 1, 101), 'speed')

    # Apply params
    for v, name in [(temperature, 'temperature'), (flavor, 'flavor'), (size, 'size'),
                    (attentiveness, 'attentiveness'), (friendliness, 'friendliness'), (speed, 'speed')]:
        v['poor'] = fuzz.trimf(v.universe, params[name]['poor'])
        v['average'] = fuzz.trimf(v.universe, params[name]['average'])
        v['good'] = fuzz.trimf(v.universe, params[name]['good'])

    # -- Intermediates (Output of Stage 1) --
    food_quality = ctrl.Consequent(np.linspace(0, 1, 101), 'food_quality')
    service_quality = ctrl.Consequent(np.linspace(0, 1, 101), 'service_quality')

    for v, name in [(food_quality, 'food_quality'), (service_quality, 'service_quality')]:
        v['poor'] = fuzz.trimf(v.universe, params[name]['poor'])
        v['average'] = fuzz.trimf(v.universe, params[name]['average'])
        v['good'] = fuzz.trimf(v.universe, params[name]['good'])

    # -- Intermediates (Input to Stage 2) --
    food_quality_in = ctrl.Antecedent(np.linspace(0, 1, 101), 'food_quality_in')
    service_quality_in = ctrl.Antecedent(np.linspace(0, 1, 101), 'service_quality_in')

    for v, name in [(food_quality_in, 'food_quality'), (service_quality_in, 'service_quality')]:
        v['poor'] = fuzz.trimf(v.universe, params[name]['poor'])
        v['average'] = fuzz.trimf(v.universe, params[name]['average'])
        v['good'] = fuzz.trimf(v.universe, params[name]['good'])

    # -- Final Output --
    tip = ctrl.Consequent(np.linspace(0, 1, 101), 'tip')
    tip['poor'] = fuzz.trimf(tip.universe, params['tip']['poor'])
    tip['average'] = fuzz.trimf(tip.universe, params['tip']['average'])
    tip['good'] = fuzz.trimf(tip.universe, params['tip']['good'])

    rules = define_rules(temperature, flavor, size, attentiveness, friendliness, speed,
                         food_quality, service_quality, food_quality_in, service_quality_in, tip)

    food_ctrl = ctrl.ControlSystem(rules[0])
    service_ctrl = ctrl.ControlSystem(rules[1])
    tip_ctrl = ctrl.ControlSystem(rules[2])

    return (food_ctrl, service_ctrl, tip_ctrl)

# ==========================================
# 4. Execution & Fitness
# ==========================================
def execute_fuzzy_inference(food_ctrl, service_ctrl, tip_ctrl, inputs):
    failed_flag = False

    def run_stage(control_sys, input_map, output_key):
        nonlocal failed_flag
        sim = ctrl.ControlSystemSimulation(control_sys)

        for key, val in input_map.items():
            sim.input[key] = val

        try:
            sim.compute()
            result = sim.output.get(output_key)
            if result is None: raise ValueError
            return result
        except:
            failed_flag = True
            return 0.5

    food_val = run_stage(food_ctrl, {
        'temperature': inputs['temperature'],
        'flavor':      inputs['flavor'],
        'size':        inputs['size']
    }, 'food_quality')

    service_val = run_stage(service_ctrl, {
        'attentiveness': inputs['attentiveness'],
        'friendliness':  inputs['friendliness'],
        'speed':         inputs['speed']
    }, 'service_quality')

    final_tip = run_stage(tip_ctrl, {
        'food_quality_in':    food_val,
        'service_quality_in': service_val
    }, 'tip')

    return final_tip, failed_flag

def fitness(chromosome, X_train, y_train):
    params = chromosome_to_params(chromosome)
    food_ctrl, service_ctrl, tip_ctrl = setup_fuzzy_system(params)

    cumulative_error = 0.0
    failure_cost = 2.0
    keys = ["temperature", "flavor", "size", "attentiveness", "friendliness", "speed"]

    for features, target in zip(X_train, y_train):
        input_map = dict(zip(keys, features))

        prediction, failed = execute_fuzzy_inference(food_ctrl, service_ctrl, tip_ctrl, input_map)

        loss = abs(prediction - target)

        if failed:
            loss += failure_cost

        cumulative_error += loss

    return cumulative_error

def ask_user_input(prompt):
    while True:
        try:
            val = float(input(prompt))
            if 0 <= val <= 10:
                return val
            print("Please enter a number between 0 and 10.")
        except ValueError:
            print("Invalid input. Please enter a number.")

def interactive_testing(best_params):
    print("\n" + "="*40)
    print("      INTERACTIVE TIP CALCULATOR")
    print("="*40)
    print("Enter ratings from 0 (Poor) to 10 (Excellent).")

    # Rebuild system with best genes
    food_ctrl, service_ctrl, tip_ctrl = setup_fuzzy_system(best_params)

    while True:
        print("\n--- New Customer Case ---")
        try:
            # Collect inputs (Divide by 10 to normalize to 0-1 range)
            inputs = {
                "temperature": ask_user_input("Food Temperature (0-10): ") / 10.0,
                "flavor":      ask_user_input("Food Flavor (0-10): ")      / 10.0,
                "size":        ask_user_input("Portion Size (0-10): ")     / 10.0,
                "attentiveness": ask_user_input("Attentiveness (0-10): ")  / 10.0,
                "friendliness":  ask_user_input("Friendliness (0-10): ")   / 10.0,
                "speed":         ask_user_input("Speed of Service (0-10): ") / 10.0
            }

            tip_norm, failure = execute_fuzzy_inference(food_ctrl, service_ctrl, tip_ctrl, inputs)

            tip_percent = tip_norm * 30.0

            print(f"\n>>> Recommended Tip: {tip_percent:.2f}%")

            if failure:
                print("(Note: The system used a fallback value for this case)")

        except KeyboardInterrupt:
            print("\nExiting...")
            break

        cont = input("\nTest another case? (y/n): ").strip().lower()
        if cont != 'y':
            print("Goodbye!")
            break

# ==========================================
# 5. GA Configuration & Main Loop
# ==========================================
def configure_ga(X_train, y_train):
    global GENE_COUNTER
    GENE_COUNTER = 0

    ga = eg.GA()
    # 9 variables * 3 MFs each = 27 genes
    ga.chromosome_length = 27
    ga.population_size = 20
    ga.target_fitness_type = "min"
    ga.fitness_function_impl = lambda chrom: fitness(chrom, X_train, y_train)
    ga.generation_goal = 5

    # Link the custom gene generator
    ga.gene_impl = lambda: gene_generation()

    return ga

if __name__ == "__main__":
    if os.path.exists("/content/database.db"):
        os.remove("/content/database.db")
    if os.path.exists("/content/database.db"):
        os.remove("/content/database.db")

    # 1. Load Data
    X_train, y_train, X_test, y_test = load_data()

    if len(X_train) > 0:
        # 2. Setup & Train GA
        ga = configure_ga(X_train, y_train)

        print("Starting Evolution...")
        for generation in range(ga.generation_goal):
            ga.evolve(1)
            ga.sort_by_best_fitness()
            best = ga.population[0]
            print(f"Gen {generation+1}: Best Fitness1 = {best.fitness:.4f}")

        # 3. Evaluation
        best_chrom = ga.population[0]
        best_params = chromosome_to_params(best_chrom)

        food_ctrl, service_ctrl, tip_ctrl = setup_fuzzy_system(best_params)
        test_error = 0
        for i in range(len(X_test)):
            inputs = {
                "temperature": X_test[i][0], "flavor": X_test[i][1], "size": X_test[i][2],
                "attentiveness": X_test[i][3], "friendliness": X_test[i][4], "speed": X_test[i][5]
            }
            pred, _ = execute_fuzzy_inference(food_ctrl, service_ctrl, tip_ctrl, inputs)
            test_error += abs(pred - y_test[i])

        print(f"\nFinal Test MAE: {test_error / len(X_test):.4f}")

        # 4. Start Interactive Testing
        interactive_testing(best_params)

    else:
        print("Skipping execution: No data found.")
