"""
Hybrid A* Path Planning
Simple implementation for car-like robots
"""
import numpy as np
import heapq
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

# ============ Vehicle Model ============

class Car:
    """Simple car parameters"""
    def __init__(self):
        self.wheelbase = 2.5      # distance between axles
        self.max_steer = 0.5      # max steering angle (rad)
        self.length = 4.0
        self.width = 1.8
        self.rear_hang = 0.8      # rear axle to back
    
    @property
    def min_radius(self):
        return self.wheelbase / np.tan(self.max_steer)


def move_car(x, y, yaw, steer, dist, wheelbase):
    """Move car using bicycle model"""
    if abs(steer) < 0.001:
        # straight line
        x += dist * np.cos(yaw)
        y += dist * np.sin(yaw)
    else:
        # arc
        radius = wheelbase / np.tan(steer)
        beta = dist / radius
        x += radius * (np.sin(yaw + beta) - np.sin(yaw))
        y += radius * (np.cos(yaw) - np.cos(yaw + beta))
        yaw += beta
    
    # keep yaw in [-pi, pi]
    yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
    return x, y, yaw


# ============ Grid Map ============

class GridMap:
    """Occupancy grid"""
    def __init__(self, width, height, cell_size=0.2):
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.cols = int(width / cell_size)
        self.rows = int(height / cell_size)
        self.data = np.zeros((self.rows, self.cols), dtype=np.uint8)
    
    def add_box(self, cx, cy, w, h):
        """Add rectangular obstacle"""
        x1, x2 = cx - w/2, cx + w/2
        y1, y2 = cy - h/2, cy + h/2
        
        c1, c2 = int(x1/self.cell_size), int(x2/self.cell_size)
        r1, r2 = int(y1/self.cell_size), int(y2/self.cell_size)
        
        c1, c2 = max(0, c1), min(self.cols-1, c2)
        r1, r2 = max(0, r1), min(self.rows-1, r2)
        
        self.data[r1:r2+1, c1:c2+1] = 1
    
    def is_free(self, x, y):
        """Check if point is free"""
        c = int(x / self.cell_size)
        r = int(y / self.cell_size)
        if 0 <= c < self.cols and 0 <= r < self.rows:
            return self.data[r, c] == 0
        return False


# ============ Collision Check ============

def get_car_corners(x, y, yaw, car):
    """Get car corner positions"""
    cos_y, sin_y = np.cos(yaw), np.sin(yaw)
    
    front = car.length - car.rear_hang
    rear = -car.rear_hang
    hw = car.width / 2
    
    corners = []
    for lx, ly in [(front, hw), (front, -hw), (rear, -hw), (rear, hw)]:
        wx = x + lx * cos_y - ly * sin_y
        wy = y + lx * sin_y + ly * cos_y
        corners.append((wx, wy))
    return corners


def check_car_collision(x, y, yaw, car, grid):
    """Check if car collides with obstacles"""
    corners = get_car_corners(x, y, yaw, car)
    
    # check corners
    for cx, cy in corners:
        if not grid.is_free(cx, cy):
            return True
    
    # check edges (sample points along boundary)
    for i in range(4):
        x1, y1 = corners[i]
        x2, y2 = corners[(i+1) % 4]
        for t in np.linspace(0, 1, 5):
            px = x1 + t * (x2 - x1)
            py = y1 + t * (y2 - y1)
            if not grid.is_free(px, py):
                return True
    
    return False


# ============ Heuristic ============

def compute_heuristic_map(grid, goal_x, goal_y):
    """Dijkstra from goal to get distances"""
    h_map = np.full((grid.rows, grid.cols), np.inf)
    
    gc = int(goal_x / grid.cell_size)
    gr = int(goal_y / grid.cell_size)
    
    if not (0 <= gc < grid.cols and 0 <= gr < grid.rows):
        return h_map
    
    h_map[gr, gc] = 0
    pq = [(0, gr, gc)]
    
    moves = [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]
    costs = [1, 1, 1, 1, 1.414, 1.414, 1.414, 1.414]
    
    while pq:
        d, r, c = heapq.heappop(pq)
        if d > h_map[r, c]:
            continue
        
        for (dr, dc), cost in zip(moves, costs):
            nr, nc = r + dr, c + dc
            if 0 <= nr < grid.rows and 0 <= nc < grid.cols:
                if grid.data[nr, nc] == 0:
                    nd = d + cost * grid.cell_size
                    if nd < h_map[nr, nc]:
                        h_map[nr, nc] = nd
                        heapq.heappush(pq, (nd, nr, nc))
    
    return h_map


def get_heuristic(x, y, yaw, goal_x, goal_y, goal_yaw, h_map, grid, min_radius):
    """Combined heuristic"""
    # obstacle-aware distance
    c = int(x / grid.cell_size)
    r = int(y / grid.cell_size)
    if 0 <= c < grid.cols and 0 <= r < grid.rows:
        h_obs = h_map[r, c]
    else:
        h_obs = np.inf
    
    # euclidean + turning estimate
    dx, dy = goal_x - x, goal_y - y
    dist = np.sqrt(dx*dx + dy*dy)
    
    angle_to_goal = np.arctan2(dy, dx)
    turn1 = abs(yaw - angle_to_goal)
    turn2 = abs(goal_yaw - angle_to_goal)
    turn1 = min(turn1, 2*np.pi - turn1)
    turn2 = min(turn2, 2*np.pi - turn2)
    
    h_turn = dist + 0.5 * min_radius * (turn1 + turn2)
    
    return max(h_obs, h_turn)


# ============ Hybrid A* ============

class Node:
    """Search node"""
    def __init__(self, x, y, yaw, g=0, h=0, parent=None, steer=0, direction=1):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.g = g
        self.h = h
        self.parent = parent
        self.steer = steer
        self.direction = direction
    
    @property
    def f(self):
        return self.g + self.h
    
    def __lt__(self, other):
        return self.f < other.f
    
    def bucket(self, xy_res, n_yaw):
        """Discretize for visited check"""
        xi = int(self.x / xy_res)
        yi = int(self.y / xy_res)
        yi_yaw = int((self.yaw + np.pi) / (2*np.pi / n_yaw)) % n_yaw
        return (xi, yi, yi_yaw)


def hybrid_astar(start, goal, grid, car, 
                 xy_res=0.5, n_yaw=72, step=1.5, n_steer=5,
                 allow_reverse=True, max_iter=30000):
    """
    Hybrid A* path planning
    
    start: (x, y, yaw)
    goal: (x, y, yaw)
    """
    sx, sy, syaw = start
    gx, gy, gyaw = goal
    
    # check start/goal
    if check_car_collision(sx, sy, syaw, car, grid):
        print("Start in collision!")
        return None
    if check_car_collision(gx, gy, gyaw, car, grid):
        print("Goal in collision!")
        return None
    
    # precompute heuristic
    h_map = compute_heuristic_map(grid, gx, gy)
    
    # steering angles to try
    steers = np.linspace(-car.max_steer, car.max_steer, n_steer)
    
    # directions
    dirs = [1, -1] if allow_reverse else [1]
    
    # init
    start_node = Node(sx, sy, syaw)
    start_node.h = get_heuristic(sx, sy, syaw, gx, gy, gyaw, h_map, grid, car.min_radius)
    
    open_list = [start_node]
    visited = {}
    visited[start_node.bucket(xy_res, n_yaw)] = start_node.g
    
    goal_tol_xy = 0.8
    goal_tol_yaw = 0.15
    
    for iteration in range(max_iter):
        if not open_list:
            break
        
        curr = heapq.heappop(open_list)
        
        # goal check
        dx = curr.x - gx
        dy = curr.y - gy
        if np.sqrt(dx*dx + dy*dy) < goal_tol_xy:
            dyaw = abs(curr.yaw - gyaw)
            dyaw = min(dyaw, 2*np.pi - dyaw)
            if dyaw < goal_tol_yaw:
                # found!
                return build_path(curr)
        
        # expand
        for steer in steers:
            for d in dirs:
                # simulate motion
                nx, ny, nyaw = move_car(curr.x, curr.y, curr.yaw, 
                                        steer, d * step, car.wheelbase)
                
                # bounds check
                if not (0 < nx < grid.width and 0 < ny < grid.height):
                    continue
                
                # collision check
                if check_car_collision(nx, ny, nyaw, car, grid):
                    continue
                
                # cost
                move_cost = step
                if d < 0:
                    move_cost *= 1.5  # reverse penalty
                move_cost += 0.3 * abs(steer)  # steering penalty
                if curr.steer * steer < 0:
                    move_cost += 0.5  # direction change penalty
                
                ng = curr.g + move_cost
                
                # check if visited with better cost
                bucket = Node(nx, ny, nyaw).bucket(xy_res, n_yaw)
                if bucket in visited and visited[bucket] <= ng:
                    continue
                
                visited[bucket] = ng
                
                nh = get_heuristic(nx, ny, nyaw, gx, gy, gyaw, h_map, grid, car.min_radius)
                
                new_node = Node(nx, ny, nyaw, ng, nh, curr, steer, d)
                heapq.heappush(open_list, new_node)
        
        if iteration % 2000 == 0 and iteration > 0:
            print(f"iter {iteration}, open={len(open_list)}")
    
    print(f"No path found after {iteration} iterations")
    return None


def build_path(node):
    """Extract path from goal node"""
    path = []
    while node:
        path.append((node.x, node.y, node.yaw))
        node = node.parent
    return path[::-1]


# ============ Visualization ============

def plot_result(grid, path, start, goal, car):
    """Plot the result"""
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # grid
    extent = [0, grid.width, 0, grid.height]
    ax.imshow(grid.data, origin='lower', extent=extent, 
              cmap='Greys', alpha=0.5)
    
    if path:
        # path line
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(xs, ys, 'b-', linewidth=2, label='Path')
        
        # car footprints
        for i in range(0, len(path), max(1, len(path)//15)):
            x, y, yaw = path[i]
            corners = get_car_corners(x, y, yaw, car)
            poly = Polygon(corners, fill=False, edgecolor='blue', alpha=0.4)
            ax.add_patch(poly)
    
    # start car
    corners = get_car_corners(start[0], start[1], start[2], car)
    ax.add_patch(Polygon(corners, facecolor='green', edgecolor='darkgreen', alpha=0.7))
    ax.plot(start[0], start[1], 'go', markersize=10, label='Start')
    
    # goal car
    corners = get_car_corners(goal[0], goal[1], goal[2], car)
    ax.add_patch(Polygon(corners, facecolor='red', edgecolor='darkred', alpha=0.7))
    ax.plot(goal[0], goal[1], 'ro', markersize=10, label='Goal')
    
    ax.set_xlim(0, grid.width)
    ax.set_ylim(0, grid.height)
    ax.set_aspect('equal')
    ax.legend()
    ax.set_title('Hybrid A* Path')
    ax.grid(True, alpha=0.3)
    
    return fig, ax


# ============ Main ============

if __name__ == "__main__":
    print("Hybrid A* Path Planning")
    print("=" * 40)
    
    # setup
    car = Car()
    grid = GridMap(30, 25, cell_size=0.2)
    
    # add obstacles
    grid.add_box(10, 5, 3, 8)
    grid.add_box(10, 18, 4, 6)
    grid.add_box(20, 12, 3, 10)
    grid.add_box(5, 12, 2, 4)
    
    # start and goal
    start = (3, 3, 0)
    goal = (25, 20, np.pi/2)
    
    print(f"Start: ({start[0]}, {start[1]}, {np.degrees(start[2]):.0f}°)")
    print(f"Goal:  ({goal[0]}, {goal[1]}, {np.degrees(goal[2]):.0f}°)")
    print()
    
    # plan
    path = hybrid_astar(start, goal, grid, car)
    
    if path:
        print(f"\nPath found! {len(path)} waypoints")
        
        # path length
        length = sum(np.sqrt((path[i][0]-path[i-1][0])**2 + 
                            (path[i][1]-path[i-1][1])**2) 
                    for i in range(1, len(path)))
        print(f"Path length: {length:.1f} m")
    
    # plot
    fig, ax = plot_result(grid, path, start, goal, car)
    plt.savefig('motion_planning/hybrid_astar_result.png', dpi=150, bbox_inches='tight')
    print("\nSaved: motion_planning/hybrid_astar_result.png")
    plt.show()
