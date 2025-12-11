from Agent import Agent
from GameBoard import GameBoard
from evaluation_functions import EvaluationFunction, EVAL_CONFIGS
import numpy as np

# Constantes de movimiento
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3


class ExpectimaxAgent(Agent):

    
    def __init__(self, depth=3, eval_config='balanced'):

        self.depth = depth
        
        if isinstance(eval_config, str):
            self.eval_function = EVAL_CONFIGS.get(eval_config, EVAL_CONFIGS['balanced'])
        else:
            self.eval_function = eval_config
        
        self.nodes_explored = 0
    
    def play(self, board: GameBoard) -> int:

        self.nodes_explored = 0
        
        available_moves = board.get_available_moves()
        
        if not available_moves:
            return UP
        
        if len(available_moves) == 1:
            return available_moves[0]
        
        best_move = None
        best_score = float('-inf')
        
        for move in available_moves:
            board_clone = board.clone()
            board_clone.move(move)
            
            score = self.expected_value(board_clone, self.depth - 1)
            
            if score > best_score:
                best_score = score
                best_move = move
        
        return best_move if best_move is not None else available_moves[0]
    
    def maximize(self, board: GameBoard, depth: int) -> float:

        self.nodes_explored += 1
        
        available_moves = board.get_available_moves()
        
        if depth == 0 or not available_moves:
            return self.heuristic_utility(board)
        
        max_score = float('-inf')
        
        for move in available_moves:
            board_clone = board.clone()
            board_clone.move(move)
            
            score = self.expected_value(board_clone, depth - 1)
            max_score = max(max_score, score)
        
        return max_score
    
    def expected_value(self, board: GameBoard, depth: int) -> float:

        self.nodes_explored += 1
        
        available_cells = board.get_available_cells()
        
        if depth == 0 or not available_cells:
            return self.heuristic_utility(board)
        
        expected_score = 0
        num_cells = len(available_cells)
        
        cell_probability = 1.0 / num_cells
        
        tile_probabilities = {2: 0.9, 4: 0.1}
        
        cells_to_explore = available_cells
        if len(available_cells) > 8:
            priority_cells = self._prioritize_cells(available_cells, board)
            cells_to_explore = priority_cells[:8]
            cell_probability = 1.0 / len(cells_to_explore)
        
        for cell in cells_to_explore:
            for tile_value, tile_prob in tile_probabilities.items():
                board_clone = board.clone()
                board_clone.insert_tile(cell, tile_value)
                
                probability = cell_probability * tile_prob
                
                score = self.maximize(board_clone, depth - 1)
                expected_score += probability * score
        
        return expected_score
    
    def _prioritize_cells(self, cells: list, board: GameBoard) -> list:
        priority_map = {
            (0, 0): 4, (0, 3): 4, (3, 0): 4, (3, 3): 4,
            (0, 1): 3, (0, 2): 3, (1, 0): 3, (1, 3): 3,
            (2, 0): 3, (2, 3): 3, (3, 1): 3, (3, 2): 3,
            (1, 1): 2, (1, 2): 2, (2, 1): 2, (2, 2): 2
        }
        
        sorted_cells = sorted(
            cells,
            key=lambda cell: priority_map.get(cell, 1),
            reverse=True
        )
        
        return sorted_cells
    
    def heuristic_utility(self, board: GameBoard) -> float:
        return self.eval_function.evaluate(board)
    
    def get_statistics(self) -> dict:

        return {
            'nodes_explored': self.nodes_explored,
            'depth': self.depth,
            'algorithm': 'Expectimax'
        }

