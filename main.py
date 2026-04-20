import pygame
from game import GameLogic
from ai.bfs import BFS
from ai.astar import AStar
from ai.rl import DQNPlaceholder
from ai.dfs import DFS
from ai.dijkstra import Dijkstra
from ai.greedy import Greedy
from ai.hamiltonian import HamiltonianCycle
from ui.panel import ControlPanel
from ui.components import COLORS

WINDOW_WIDTH, WINDOW_HEIGHT = 1000, 700
GAME_AREA_SIZE = 700

class SimulatorApp:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Snake AI — DQN Auto-Train")
        self.clock = pygame.time.Clock()

        self.grid_size = 20
        self.game = GameLogic(self.grid_size)
        self.panel = ControlPanel(GAME_AREA_SIZE, 0, WINDOW_WIDTH - GAME_AREA_SIZE, WINDOW_HEIGHT)

        self.running  = True
        self.paused   = False
        self.headless = False

        # speeds[i] = số step mỗi frame khi KHÔNG headless
        self.speeds = [1, 2, 3, 5]

        self.algos = {
            "A*":                AStar(),
            "BFS":               BFS(),
            "DFS":               DFS(),
            "Dijkstra":          Dijkstra(),
            "Greedy Best-First": Greedy(),
            "RL (DQN)":          DQNPlaceholder(),
            "Hamiltonian":       HamiltonianCycle(),
        }

        # Mặc định dùng Hamiltonian để đạt score cao
        self.panel.algo_dropdown.selected_index = list(self.algos.keys()).index("Hamiltonian")

        self.font_big = pygame.font.SysFont("Segoe UI", 30, bold=True)
        self.font_sm  = pygame.font.SysFont("Segoe UI", 16)

    def _algo(self):
        name = self.panel.algo_dropdown.options[self.panel.algo_dropdown.selected_index]
        return name, self.algos[name]

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_h:          # H = toggle headless
                    self.headless = not self.headless
                    print(f"[MAIN] Headless: {self.headless}")  # Debug
                if event.key == pygame.K_SPACE:      # Space = pause
                    self.paused = not self.paused

            if self.panel.algo_dropdown.handle_event(event):
                self.game.current_path = []
            self.panel.speed_dropdown.handle_event(event)

            if self.panel.algo_dropdown.is_open or self.panel.speed_dropdown.is_open:
                continue

            if self.panel.btn_toggle_play.handle_event(event):
                if not self.game.game_over:
                    self.paused = not self.paused
            if self.panel.btn_reset.handle_event(event):
                self.game.reset()
                self.paused = False

            self.panel.tg_path.handle_event(event)
            self.panel.tg_visit.handle_event(event)
            self.panel.tg_grid.handle_event(event)
            self.panel.tg_headless.handle_event(event)

    def draw_game(self):
        self.screen.fill(COLORS["bg_game"])
        cs = GAME_AREA_SIZE // self.grid_size

        if self.panel.tg_grid.state:
            gs = pygame.Surface((GAME_AREA_SIZE, GAME_AREA_SIZE), pygame.SRCALPHA)
            for x in range(0, GAME_AREA_SIZE, cs):
                pygame.draw.line(gs,(255,255,255,15),(x,0),(x,GAME_AREA_SIZE))
            for y in range(0, GAME_AREA_SIZE, cs):
                pygame.draw.line(gs,(255,255,255,15),(0,y),(GAME_AREA_SIZE,y))
            self.screen.blit(gs,(0,0))

        if self.panel.tg_visit.state and self.game.visited_nodes:
            vs = pygame.Surface((cs,cs), pygame.SRCALPHA); vs.fill((150,165,166,40))
            for vx,vy in self.game.visited_nodes: self.screen.blit(vs,(vx*cs,vy*cs))

        if self.panel.tg_path.state and self.game.current_path:
            pts = [(px*cs+cs//2, py*cs+cs//2) for px,py in self.game.current_path]
            if len(pts)>1: pygame.draw.lines(self.screen,COLORS["primary"],False,pts,4)
            if pts: pygame.draw.circle(self.screen,COLORS["primary"],pts[0],6)

        fx,fy = self.game.food.position
        pygame.draw.circle(self.screen,(231,76,60,100),(fx*cs+cs//2,fy*cs+cs//2),cs//1.5)
        pygame.draw.circle(self.screen,COLORS["danger"],(fx*cs+cs//2,fy*cs+cs//2),cs//2.5)

        body = self.game.snake.body
        for i,(sx,sy) in enumerate(body):
            r = pygame.Rect(sx*cs+1,sy*cs+1,cs-2,cs-2)
            if i==0:
                pygame.draw.rect(self.screen,COLORS["success"],r,border_radius=6)
                if len(body)>1:
                    ddx,ddy=body[0][0]-body[1][0],body[0][1]-body[1][1]
                    cx,cy=sx*cs+cs//2,sy*cs+cs//2; ec=COLORS["bg_game"]
                    if ddx==1:   [pygame.draw.circle(self.screen,ec,(cx+4,cy+p),3) for p in(-4,4)]
                    elif ddx==-1:[pygame.draw.circle(self.screen,ec,(cx-4,cy+p),3) for p in(-4,4)]
                    elif ddy==1: [pygame.draw.circle(self.screen,ec,(cx+p,cy+4),3) for p in(-4,4)]
                    elif ddy==-1:[pygame.draw.circle(self.screen,ec,(cx+p,cy-4),3) for p in(-4,4)]
            else:
                pygame.draw.rect(self.screen,(39,174,96),r,border_radius=4)

    def draw_headless(self, algo_name, algo):
        self.screen.fill((12,12,12))
        lines = [
            ("⚡  HEADLESS TRAINING", COLORS["warning"], self.font_big),
            (f"Algorithm : {algo_name}", COLORS["text"], self.font_sm),
        ]
        if hasattr(algo,"n_games") and algo.n_games > 0:
            mean = algo.total_score / algo.n_games
            lines += [
                (f"Games     : {algo.n_games}", COLORS["text"], self.font_sm),
                (f"Best score: {algo.best_score}", COLORS["success"], self.font_sm),
                (f"Mean score: {mean:.1f}", COLORS["primary"], self.font_sm),
                (f"Epsilon   : {algo.epsilon:.4f}", COLORS["text_muted"], self.font_sm),
                (f"Memory    : {len(algo.memory):,} / {algo.memory.maxlen:,}", COLORS["text_muted"], self.font_sm),
            ]
        lines += [("","",""),("Press H → bật render  |  Space → pause", COLORS["text_muted"], self.font_sm)]
        y = 160
        for item in lines:
            if item[0]=="": y+=10; continue
            txt,col,font=item
            s=font.render(txt,True,col)
            self.screen.blit(s,s.get_rect(center=(GAME_AREA_SIZE//2,y))); y+=38

    def run(self):
        while self.running:
            self.handle_events()
            algo_name, algo = self._algo()
            spd_idx = self.panel.speed_dropdown.selected_index

            # x∞ speed → force headless
            if spd_idx == 3:
                self.headless = True
            else:
                self.headless = self.panel.tg_headless.state

            if not self.paused:
                n_steps = 500 if self.headless else self.speeds[spd_idx]
                for _ in range(n_steps):
                    self.game.step(algo)

            # Render
            if self.headless:
                self.draw_headless(algo_name, algo)
            else:
                self.draw_game()

            # Panel
            status = "GAME OVER" if self.game.game_over else ("Paused" if self.paused else "Running")
            rl_info = ""
            if hasattr(algo,"n_games"):
                rl_info = f"  [#{algo.n_games} best={algo.best_score}]"
            self.panel.draw(self.screen, {
                "Score":     self.game.score,
                "Steps":     self.game.steps,
                "Length":    len(self.game.snake.body),
                "Time/Step": f"{self.game.last_step_time:.4f}s",
                "Status":    status + rl_info,
            })

            pygame.display.flip()
            self.clock.tick(60 if self.headless else 30)

        pygame.quit()

if __name__ == "__main__":
    app = SimulatorApp()
    app.run()
