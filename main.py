"""
Introduction to AI and Data Science: exercise 1
The goal is to check whether an 8-puzzle is solvable, and to implement two heuristics (Hamming et Manhattan).
These heuristics will have their memory usage and, computation time measured and compared over 100 random searches.

If you are reading through this code for the first time, the recommended function read-order is:
check_tile_length(), check_solvability()
hamming(), manhattan()
get_neighbours(), generate_random_puzzle()
a_star(), compare_heuristics()

Made in collaboration by Mustafa Talab and Philip Ebinger
"""
import time
import heapq
import random



# -------- HELPER FUNCTIONS -------- #

def check_tile_length(tiles):
    """
    Helper function that raises error if tiles is the correct length
    """
    if len(tiles) != 9:
        raise ValueError("Array length invalid: must contain exactly 9 tiles!")

def check_solvability(tiles):
    """
    Function to check if an 8 puzzle is solvable.
    Takes in an array of 9 integers, with 0 being the 'blank'.
    It checks if the number of inversions is even, only then is the puzzle solvable.
    :param tiles: integer array equalling 8-puzzle
    :return: bool if # of inversion is even
    """
    check_tile_length(tiles)
    inversion = 0

    """
    Double loop that goes through the array and counts the number of inversions.
    "base" is the current tile being examined and compared to the tiles coming after it.
    "follower" is the tile currently being compared to "base".
    If "base" is greater than "follower" then an inversion is added to the counter.
    """
    for base in range(0, 9):
        for follower in range(base + 1, 9):
            if tiles[follower] != 0 and tiles[base] != 0 and tiles[base] > tiles[follower]:
                inversion += 1

    return inversion % 2 == 0

def get_neighbours(tiles):
    """
    Generate all valid 'neighbor states' by moving the blank tile
    Essential for A* since each neighbor represents a valid next move
    :param tiles: integer array equalling 8-puzzle
    :return: all valid next board states after one legal move
    """
    index = tiles.index(0) # find current position
    row, col = divmod(index, 3) # convert into 2D grid
    moves = []
    directions = [(-1,0), (1,0), (0,-1), (0,1)] #up, down, left, right

    for delta_row, delta_col in directions:
        new_row, new_col = row + delta_row, col + delta_col
        # check if we are still within the grid
        if 0 <= new_row < 3 and 0 <= new_col < 3:
            new_index = new_row * 3 + new_col # convert new position back into 1D index
            new_tiles = tiles.copy() # create copy of current board since lists are mutable, no overwrites here
            # Swap blank with adjacent tile
            new_tiles[index], new_tiles[new_index] = new_tiles[new_index], new_tiles[index]
            moves.append(new_tiles) # store this new config as a legal next move

    return moves

def generate_random_puzzle():
    """
    Generate a random solvable 8-puzzle configuration
    Note: current implementation only allows for one goal state with the blank at the 9th tile
    :return: randomly generated 8-puzzle in a 1D array format
    """
    tiles = list(range(9))
    random.shuffle(tiles)
    while not check_solvability(tiles) or tiles == [1, 2, 3, 4, 5, 6, 7, 8, 0]:
        random.shuffle(tiles) # we shuffle is not solvable, or we reach the goal state by accident
    return tiles

# -------- HEURISTICS -------- #

def hamming(tiles):
    """
    Hamming / misplaced tiles checks how many tiles are in the wrong position (ignoring blank).
    For every tile that is not in the right place, add 1.
    :param tiles: integer array equalling 8-puzzle
    :return: number of tiles in incorrect position
    """
    check_tile_length(tiles)
    goal = [1, 2, 3, 4, 5, 6, 7, 8, 0]
    misplaced = 0
    for current in range(9):
        if tiles[current] != 0 and tiles[current] != goal[current]:
            misplaced += 1
    return misplaced

def manhattan(tiles):
    """
    Manhattan distance checks how far away from the goal position misplaced tiles are,
    which provides a more accurate estimate in comparison to Hamming.
    The total Manhattan distance is the sum of every tile's distance.
    :param tiles: integer array equalling 8-puzzle
    :return: Manhattan distance
    """
    check_tile_length(tiles)
    distance = 0

    """
    This will be a simple explanation of divmod, feel free to skip.
    divmod is a built-in function that divides parameter 1 by parameter 2 and returns a tuple.
    The tuple equals (quotient, remainder), e.g. divmod(7, 3) --> returns (2, 1)
    """
    for index, value in enumerate(tiles):
        if value != 0:
            # Current position, also converts 1D array into 2D grid position
            current_row, current_col = divmod(index, 3)
            # Goal position
            goal_row, goal_col = divmod(value - 1, 3)
            # abs returns the absolute value of x, ergo it removes any negative signs.
            # its necessary since in Manhattan, we ignore direction, making it possible,
            # for negatives to appear.
            distance += abs(current_row - goal_row) + abs(current_col - goal_col)
    return distance

def compare_heuristics(num_trials=100):
    """
    Run 100 random solvable puzzles for both heuristics and compare performance
    :param num_trials: number of trials
    :return:
    """
    hamming_nodes, hamming_time = [], []
    manhattan_nodes, manhattan_time = [], []

    for index in range(num_trials):
        puzzle = generate_random_puzzle()

        nodes_h, time_h = a_star(puzzle.copy(), hamming)
        nodes_m, time_m = a_star(puzzle.copy(), manhattan)

        hamming_nodes.append(nodes_h)
        manhattan_nodes.append(nodes_m)
        hamming_time.append(time_h)
        manhattan_time.append(time_m)

    print("=== Results over ", num_trials, " random solvable puzzles ===")
    print(f"Hamming - Avg. nodes expanded: {sum(hamming_nodes)/num_trials:.2f}")
    print(f"Manhattan - Avg. nodes expanded: {sum(manhattan_nodes)/num_trials:.2f}")
    print(f"Hamming - Avg. time: {sum(hamming_time)/num_trials:.6f}s")
    print(f"Manhattan - Avg. time: {sum(manhattan_time)/num_trials:.6f}s")

# -------- ALGORITHM -------- #

def a_star(start, heuristic):
    """
    A* is a pathfinding and graph-searching algorithm. It looks for the shortest path between
    a start state and a goal state.
    Every tile arrangement is treated as a node in the search graph.
    A* keeps a list (open_set) of nodes that could lead to a solution,
    and always picks the most promising one to expand next.
    To decide which node to expand next, it calculates: f(n) = g(n) + h(n)
        where: g(n) = how many moves made so far, h(n) estimated cost to reach goal state (using heuristic)
               and f(n) being the total estimated cost of the path
    :param start:
    :param heuristic:
    :return: number of expanded nodes and total time taken
    """
    start_time = time.perf_counter()
    goal = [1, 2, 3, 4, 5, 6, 7, 8, 0]

    # open_set: min-heap of triples (f, g, state)
    # g is being kept in order to avoid recomputing later
    # state is the current board config as a list (kept mutable for cheap neighbour gen)
    open_set = []

    # Push start state with f(start) = 0 + h(start), adds new item to heap
    heapq.heappush(open_set, (heuristic(start), 0, start))
    # = g(n), tuple(state) (immutable) is used so it's hashable and can live in a dictionary
    # REMINDER: a dictionary stores key-value pairs
    g_cost = {tuple(start): 0}
    expanded_nodes = 0

    while open_set: # A* loop, continues if there are states left to explore
        throwaway, moves_made, current = heapq.heappop(open_set) # removes and returns smallest item in heap
        expanded_nodes += 1 # Gentlemen, we just expanded a node

        if current == goal: # Goal test
            end_time = time.perf_counter()
            return expanded_nodes, end_time - start_time

        for neighbour in get_neighbours(current): # expand node by generating all valid blank moves
            new_g = moves_made + 1
            t_neighbor = tuple (neighbour) # convert to tuple for dict. key (neighbour is list for easy swapping)

            # if neighbour not seen or cheaper path found, record and push
            if t_neighbor not in g_cost or new_g < g_cost[t_neighbor]:
                g_cost[t_neighbor] = new_g
                f = new_g + heuristic(neighbour) # comput f = g' + h' and push
                heapq.heappush(open_set, (f, new_g, neighbour))

    end_time = time.perf_counter()
    return expanded_nodes, end_time - start_time


# -------- MAIN -------- #

def main():
    # run this file by going 'python main.py' in terminal
    print("\nComparing Hamming vs Manhattan heuristics on 100 random 8-puzzles...\n")
    compare_heuristics()


if __name__ == "__main__":
    main()
