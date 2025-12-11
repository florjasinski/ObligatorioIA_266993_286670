import numpy as np
from GameBoard import GameBoard

class EvaluationFunction:
    
    def __init__(self, smoothness_weight=0.1, value_weight=1.0, empty_weight=2.7, monotonicity_weight=1.0):
        self.smoothness_weight = smoothness_weight
        self.value_weight = value_weight
        self.empty_weight = empty_weight
        self.monotonicity_weight = monotonicity_weight
    
    def evaluate(self, board: GameBoard) -> float:
        smoothness = self.calculate_smoothness(board)
        board_value = self.calculate_board_value(board)
        empty_cells = self.calculate_empty_cells(board)
        monotonicity = self.calculate_monotonicity(board)
        
        total_score = (
            self.smoothness_weight * smoothness +
            self.value_weight * board_value +
            self.empty_weight * empty_cells +
            self.monotonicity_weight * monotonicity
        )
        
        return total_score
    
    def calculate_smoothness(self, board: GameBoard) -> float:
 
        grid = board.grid
        smoothness = 0
        

        sqrt_grid = np.sqrt(grid)
        

        for i in range(3):
            for j in range(4):
                smoothness += abs(sqrt_grid[i][j] - sqrt_grid[i+1][j])
        
        for i in range(4):
            for j in range(3):
                smoothness += abs(sqrt_grid[i][j] - sqrt_grid[i][j+1])
        
        return -smoothness
    
    def calculate_board_value(self, board: GameBoard) -> float:

        return np.sum(board.grid ** 2)
    
    def calculate_empty_cells(self, board: GameBoard) -> float:

        empty_count = len(board.get_available_cells())
        return empty_count
    
    def calculate_monotonicity(self, board: GameBoard) -> float:
        grid = board.grid
        monotonicity = 0
        
        for i in range(4):
            increasing = 0
            decreasing = 0
            for j in range(3):
                if grid[i][j] != 0 and grid[i][j+1] != 0:
                    if grid[i][j] < grid[i][j+1]:
                        increasing += grid[i][j+1] - grid[i][j]
                    else:
                        decreasing += grid[i][j] - grid[i][j+1]
            monotonicity += max(increasing, decreasing)
        
        for j in range(4):
            increasing = 0
            decreasing = 0
            for i in range(3):
                if grid[i][j] != 0 and grid[i+1][j] != 0:
                    if grid[i][j] < grid[i+1][j]:
                        increasing += grid[i+1][j] - grid[i][j]
                    else:
                        decreasing += grid[i][j] - grid[i+1][j]
            monotonicity += max(increasing, decreasing)
        
        return monotonicity
    
    def calculate_max_tile_position(self, board: GameBoard) -> float:
        grid = board.grid
        max_tile = board.get_max_tile()
        
        corners = [(0, 0), (0, 3), (3, 0), (3, 3)]
        for corner in corners:
            if grid[corner[0]][corner[1]] == max_tile:
                return max_tile * 2
        
        edges = [(0, 1), (0, 2), (1, 0), (1, 3), (2, 0), (2, 3), (3, 1), (3, 2)]
        for edge in edges:
            if grid[edge[0]][edge[1]] == max_tile:
                return max_tile
        
        return 0



EVAL_CONFIGS = {
    'balanced': EvaluationFunction(
        smoothness_weight=0.1,
        value_weight=1.0,
        empty_weight=27000,
        monotonicity_weight=1.0
    ),
    'aggressive': EvaluationFunction(
        smoothness_weight=0.05,
        value_weight=2.0,
        empty_weight=15000,
        monotonicity_weight=0.5
    ),
    'conservative': EvaluationFunction(
        smoothness_weight=0.2,
        value_weight=0.5,
        empty_weight=40000,
        monotonicity_weight=1.5
    ),
    'value_focused': EvaluationFunction(
        smoothness_weight=0.0,
        value_weight=3.0,
        empty_weight=20000,
        monotonicity_weight=0.5
    ),
    'empty_focused': EvaluationFunction(
        smoothness_weight=0.1,
        value_weight=0.5,
        empty_weight=50000,
        monotonicity_weight=0.8
    ),
    'winner': EvaluationFunction(
        smoothness_weight=0.15,
        value_weight=2.5,
        empty_weight=35000,
        monotonicity_weight=1.8
    )
}

