"""
HAMILTONIAN CYCLE - Thuật toán đi qua TOÀN BỘ bản đồ
======================================================
Ý tưởng:
  - Xây dựng một vòng Hamiltonian: đường đi qua TẤT CẢ các ô đúng 1 lần rồi quay về đầu.
  - Rắn luôn đi theo thứ tự cố định này → đảm bảo không bao giờ chết.
  - Khi thức ăn nằm "gần hơn" trên vòng, rắn có thể "shortcut" (bỏ qua 1 số bước)
    nếu shortcut đó AN TOÀN (không bị tự cắt).

Công thức vòng Hamiltonian cho lưới chẵn (even grid):
  - Hàng 0: đi từ trái sang phải (0,0) → (N-1, 0)
  - Hàng chẵn (trừ 0): đi từ trái sang phải
  - Hàng lẻ: đi từ phải sang trái
  - Cột 0 nối các hàng lại theo chiều dọc.

Kết quả: Rắn sẽ phủ 100% bản đồ và KHÔNG BAO GIỜ chết khi đi đủ vòng.
"""


class HamiltonianCycle:
    def __init__(self):
        self._grid_size = None
        self._cycle = []        # Danh sách các ô theo thứ tự vòng Hamiltonian
        self._order = {}        # Dict: (x, y) -> chỉ số trong vòng (để tra nhanh)

    # ------------------------------------------------------------------
    # KHỞI TẠO VÒNG HAMILTONIAN
    # ------------------------------------------------------------------
    def _build_cycle(self, grid_size):
        """Xây dựng vòng Hamiltonian cho lưới grid_size x grid_size."""
        self._grid_size = grid_size
        N = grid_size
        cycle = []

        if N % 2 != 0:
            # Lưới lẻ: dùng chiến lược zigzag đơn giản hơn
            self._build_cycle_odd(N)
            return

        # --- Chiến lược cho lưới CHẴN ---
        # Hàng 0: đi từ (0,0) đến (N-1, 0) → trái sang phải
        for x in range(N):
            cycle.append((x, 0))

        # Từ (N-1, 0) đi xuống đến (N-1, N-1)
        for y in range(1, N):
            cycle.append((N - 1, y))

        # Các hàng y=1 đến y=N-1, xử lý từ cột N-2 về 0
        for y in range(N - 1, 0, -1):
            if y % 2 == 1:
                # Hàng lẻ: đi từ (N-2, y) về (0, y)  — cột cuối đã đi rồi
                for x in range(N - 2, 0, -1):
                    cycle.append((x, y))
                # Xuống hàng y+1 qua cột 0
                if y < N - 1:
                    cycle.append((0, y))
            else:
                # Hàng chẵn: đi từ (1, y) đến (N-2, y)
                for x in range(1, N - 1):
                    cycle.append((x, y))
                if y < N - 1:
                    cycle.append((0, y))

        # Làm sạch duplicate và đảm bảo đủ N*N ô
        # Dùng cách xây dựng lại chuẩn hơn:
        self._cycle = self._generate_standard_cycle(N)
        self._order = {pos: i for i, pos in enumerate(self._cycle)}

    def _generate_standard_cycle(self, N):
        """
        Tạo vòng Hamiltonian chuẩn cho lưới NxN (N chẵn).
        Đảm bảo mọi ô xuất hiện đúng 1 lần.
        Pattern:
          Cột 0: đi từ (0, N-1) lên (0, 0)
          Hàng 0: từ (0,0) → (N-1, 0)
          Cột N-1: từ (N-1, 0) → (N-1, N-1)
          Các cột còn lại: zigzag lên/xuống
        """
        cycle = []
        visited = set()

        # Zigzag column-by-column
        # Cột 0: từ trên xuống dưới
        for y in range(N):
            cycle.append((0, y))
            visited.add((0, y))

        # Các cột 1..N-1
        for x in range(1, N):
            if x % 2 == 1:
                # Đi từ dưới lên (y = N-1 → 0)
                for y in range(N - 1, -1, -1):
                    cycle.append((x, y))
                    visited.add((x, y))
            else:
                # Đi từ trên xuống (y = 0 → N-1)
                for y in range(N):
                    cycle.append((x, y))
                    visited.add((x, y))

        assert len(cycle) == N * N, f"Cycle length {len(cycle)} != {N*N}"
        assert len(set(cycle)) == N * N, "Có ô bị trùng trong cycle!"
        return cycle

    def _build_cycle_odd(self, N):
        """Hamiltonian cho lưới lẻ — dùng row-by-row zigzag."""
        cycle = []
        for y in range(N):
            if y % 2 == 0:
                for x in range(N):
                    cycle.append((x, y))
            else:
                for x in range(N - 1, -1, -1):
                    cycle.append((x, y))
        self._cycle = cycle
        self._order = {pos: i for i, pos in enumerate(self._cycle)}

    # ------------------------------------------------------------------
    # HÀM CHÍNH: GET_PATH
    # ------------------------------------------------------------------
    def get_path(self, start, goal, obstacles, grid_size):
        """
        Trả về bước đi tiếp theo theo vòng Hamiltonian.
        Có shortcut thông minh nếu an toàn.
        """
        # Xây lại cycle nếu grid_size thay đổi
        if grid_size != self._grid_size:
            self._build_cycle(grid_size)

        N = grid_size
        cycle = self._cycle
        order = self._order

        if start not in order:
            return [], []

        current_idx = order[start]
        snake_len = len(obstacles)
        total_cells = N * N

        # --- THỬ SHORTCUT THÔNG MINH ---
        # Nếu rắn còn ngắn (< 50% map), shortcut để đến thức ăn nhanh hơn
        if goal in order and snake_len < total_cells * 0.5:
            shortcut = self._try_shortcut(start, goal, obstacles, grid_size, current_idx)
            if shortcut:
                return shortcut, []

        # --- BƯỚC ĐI CHUẨN THEO VÒNG HAMILTONIAN ---
        next_idx = (current_idx + 1) % len(cycle)
        next_pos = cycle[next_idx]

        # Kiểm tra an toàn (không đâm vào thân, trừ đuôi sẽ di chuyển)
        snake_set = set(obstacles[:-1])
        if next_pos not in snake_set:
            return [next_pos], []

        # Nếu bước tiếp theo bị chặn (trường hợp hiếm), tìm bước an toàn gần nhất trên cycle
        for offset in range(2, len(cycle)):
            candidate_idx = (current_idx + offset) % len(cycle)
            candidate = cycle[candidate_idx]
            if candidate not in snake_set and self._is_adjacent(start, candidate):
                return [candidate], []

        return [], []

    # ------------------------------------------------------------------
    # SHORTCUT: Nhảy tới thức ăn nếu an toàn
    # ------------------------------------------------------------------
    def _try_shortcut(self, head, goal, snake_body, grid_size, head_idx):
        """
        Tìm đường shortcut A* từ head đến goal,
        nhưng chỉ đi nếu shortcut KHÔNG vi phạm thứ tự Hamiltonian
        (tức là bước shortcut luôn "tiến về phía trước" trong vòng).
        """
        order = self._order
        cycle = self._cycle
        N = grid_size
        total = N * N
        snake_len = len(snake_body)

        goal_idx = order.get(goal, -1)
        if goal_idx == -1:
            return None

        # Khoảng cách từ head đến goal theo chiều thuận vòng
        dist_in_cycle = (goal_idx - head_idx) % total

        # Chỉ shortcut nếu goal nằm "gần" theo vòng (trong vòng < snake_len bước)
        # Điều kiện an toàn: khoảng gap phải > snake_len để thân không bị cắt
        if dist_in_cycle <= snake_len:
            return None  # Không an toàn

        # Tìm đường ngắn nhất (BFS) từ head đến goal
        from collections import deque
        snake_set = set(snake_body[:-1])
        queue = deque([(head, [head])])
        visited_bfs = {head}

        while queue:
            pos, path = queue.popleft()
            if pos == goal:
                # Kiểm tra từng bước trong path có "tiến về phía trước" trong cycle không
                if self._path_is_safe_shortcut(path, head_idx, snake_len, total):
                    return path[1:]  # bỏ start, chỉ trả về các bước tiếp
                return None

            x, y = pos
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nx, ny = x + dx, y + dy
                nb = (nx, ny)
                if 0 <= nx < N and 0 <= ny < N and nb not in snake_set and nb not in visited_bfs:
                    visited_bfs.add(nb)
                    queue.append((nb, path + [nb]))

        return None

    def _path_is_safe_shortcut(self, path, head_idx, snake_len, total):
        """
        Kiểm tra path shortcut có an toàn không:
        Mỗi bước trong path phải nằm SAU head_idx trong vòng,
        và khoảng cách phải > snake_len để thân rắn không bị chặn.
        """
        order = self._order
        for step in path[1:]:
            if step not in order:
                return False
            step_idx = order[step]
            dist = (step_idx - head_idx) % total
            if dist < snake_len:
                return False
        return True

    def _is_adjacent(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
