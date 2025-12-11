from Agent import Agent
from GameBoard import GameBoard
from evaluation_functions import EvaluationFunction, EVAL_CONFIGS
import numpy as np

# Constantes de movimiento
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3


class MinimaxAgent(Agent):
    
    def __init__(self, depth=3, eval_config='balanced', use_alpha_beta=True):
        self.depth = depth
        self.use_alpha_beta = use_alpha_beta
        
        if isinstance(eval_config, str):
            self.eval_function = EVAL_CONFIGS.get(eval_config, EVAL_CONFIGS['balanced'])
        else:
            self.eval_function = eval_config
        
        self.nodes_explored = 0
        self.alpha_beta_prunes = 0
    
    def play(self, board: GameBoard) -> int:
        self.nodes_explored = 0
        self.alpha_beta_prunes = 0
        
        available_moves = board.get_available_moves()
        
        if not available_moves:
            return UP
        
        if len(available_moves) == 1:
            return available_moves[0]
        
        best_move = None
        best_score = float('-inf')
        alpha = float('-inf')
        beta = float('inf')
        
        for move in available_moves:
            board_clone = board.clone()
            board_clone.move(move)
            
            if self.use_alpha_beta:
                score = self.minimize(board_clone, self.depth - 1, alpha, beta)
                alpha = max(alpha, score)
            else:
                score = self.minimize(board_clone, self.depth - 1, float('-inf'), float('inf'))
            
            if score > best_score:
                best_score = score
                best_move = move
        
        return best_move if best_move is not None else available_moves[0]
    
    def maximize(self, board: GameBoard, depth: int, alpha: float, beta: float) -> float:
        self.nodes_explored += 1
        
        available_moves = board.get_available_moves()
        
        if depth == 0 or not available_moves:
            return self.heuristic_utility(board)
        
        max_score = float('-inf')
        
        for move in available_moves:
            board_clone = board.clone()
            board_clone.move(move)
            
            score = self.minimize(board_clone, depth - 1, alpha, beta)
            max_score = max(max_score, score)
            
            if self.use_alpha_beta:
                alpha = max(alpha, score)
                if beta <= alpha:
                    self.alpha_beta_prunes += 1
                    break
        
        return max_score
    
    def minimize(self, board: GameBoard, depth: int, alpha: float, beta: float) -> float:
        self.nodes_explored += 1
        
        available_cells = board.get_available_cells()
        
        if depth == 0 or not available_cells:
            return self.heuristic_utility(board)
        
        min_score = float('inf')
        
        cells_to_explore = available_cells
        if len(available_cells) > 6:
            cells_to_explore = np.random.choice(
                len(available_cells), 
                size=min(6, len(available_cells)), 
                replace=False
            )
            cells_to_explore = [available_cells[i] for i in cells_to_explore]
        
        for cell in cells_to_explore:
            for value in [2, 4]:
                board_clone = board.clone()
                board_clone.insert_tile(cell, value)
                
                score = self.maximize(board_clone, depth - 1, alpha, beta)
                min_score = min(min_score, score)
                
                if self.use_alpha_beta:
                    beta = min(beta, score)
                    if beta <= alpha:
                        self.alpha_beta_prunes += 1
                        break
            
            if self.use_alpha_beta and beta <= alpha:
                break
        
        return min_score
    
    def heuristic_utility(self, board: GameBoard) -> float:
        return self.eval_function.evaluate(board)
    
    def get_statistics(self) -> dict:
        return {
            'nodes_explored': self.nodes_explored,
            'alpha_beta_prunes': self.alpha_beta_prunes,
            'use_alpha_beta': self.use_alpha_beta,
            'depth': self.depth
        }

