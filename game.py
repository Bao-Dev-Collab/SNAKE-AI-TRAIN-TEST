import time
from snake import Snake
from food import Food
from ai.ai_controller import SnakeAIController
from ai.hamiltonian import HamiltonianCycle
from ai.rl import DQNPlaceholder

class GameLogic:
    def __init__(self, grid_size=20):
        self.grid_size  = grid_size
        self.controller = SnakeAIController(safe_mode=True)
        self.reset()

    def reset(self):
        mid = self.grid_size // 2
        self.snake        = Snake((mid, mid))
        self.food         = Food(self.grid_size)
        self.food.respawn(self.snake.body)
        self.score        = 0
        self.steps        = 0
        self.game_over    = False
        self.current_path = []
        self.visited_nodes= []
        self.last_step_time = 0

    def step(self, ai_algorithm):
        if self.game_over:
            return

        t0 = time.time()

        # ══ RL (DQN): xử lý riêng ══
        if isinstance(ai_algorithm, DQNPlaceholder):
            path, visited = ai_algorithm.get_path(
                self.snake.head(), self.food.position,
                self.snake.body,   self.grid_size
            )
            self.current_path  = path
            self.visited_nodes = visited
            self.last_step_time = time.time() - t0

            # Nếu path[0] == head → RL báo game over → auto reset
            if not path or path[0] == self.snake.head():
                self.reset()
                return

            nx, ny = path[0]
            hit_wall = not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size)
            hit_body = path[0] in self.snake.body[:-1]

            if hit_wall or hit_body:
                # Va chạm thật — để RL biết qua lần gọi kế (len giảm)
                # game.py không reset ở đây; RL detect và reset ở get_path kế tiếp
                # Nhưng ta vẫn phải move để len(body) thay đổi → dùng trick shrink không grow
                # Thực ra: cứ để game reset luôn cho đơn giản
                self.reset()
                return

            self.snake.move(path[0])
            self.steps += 1
            if path[0] == self.food.position:
                self.score += 10
                self.food.respawn(self.snake.body)
            else:
                self.snake.shrink()
            return

        # ══ Thuật toán khác ══
        if isinstance(ai_algorithm, HamiltonianCycle):
            path, visited = ai_algorithm.get_path(
                self.snake.head(), self.food.position,
                self.snake.body,   self.grid_size
            )
        else:
            path, visited = self.controller.get_next_move(
                self.snake.body, self.food.position,
                self.grid_size,  ai_algorithm
            )

        self.current_path  = path
        self.visited_nodes = visited

        next_head = path[0] if path else self._fallback()
        self.last_step_time = time.time() - t0

        if not next_head:
            self.game_over = True
            return

        self.snake.move(next_head)
        self.steps += 1
        if next_head == self.food.position:
            self.score += 10
            self.food.respawn(self.snake.body)
        else:
            self.snake.shrink()

    def _fallback(self):
        head = self.snake.head()
        best, max_space = None, -1
        for dx, dy in [(0,1),(0,-1),(1,0),(-1,0)]:
            nx, ny = head[0]+dx, head[1]+dy
            if 0<=nx<self.grid_size and 0<=ny<self.grid_size and (nx,ny) not in self.snake.body[:-1]:
                space = sum(
                    1 for ddx,ddy in [(0,1),(0,-1),(1,0),(-1,0)]
                    if 0<=nx+ddx<self.grid_size and 0<=ny+ddy<self.grid_size
                    and (nx+ddx,ny+ddy) not in self.snake.body
                )
                if space > max_space:
                    max_space, best = space, (nx,ny)
        return best
