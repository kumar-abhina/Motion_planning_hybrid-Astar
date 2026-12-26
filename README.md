# Motion Planning

Path planning for car-like robots using Hybrid A*.

![Path found by Hybrid A* from the start pose to the goal pose, around four obstacles](hybrid_astar_result.png)

## Files

- `hybrid_astar.py` - Hybrid A* implementation for non-holonomic vehicles

## What is Hybrid A*?

Regular A* works on grids and produces jagged paths. Cars can't follow these because:
- Cars have a minimum turning radius
- Cars can't move sideways
- Heading direction matters

Hybrid A* fixes this by:
- Using continuous (x, y, yaw) states
- Simulating actual car motion (bicycle model)
- Only discretizing for "have I been here before?" checks

## How it works

1. Start with car at initial pose
2. Try different steering angles (left, straight, right)
3. Simulate car motion for each steering
4. Check for collisions
5. Pick the move that gets closest to goal (using heuristic)
6. Repeat until goal reached

## Usage

```python
from hybrid_astar import Car, GridMap, hybrid_astar, plot_result

# setup
car = Car()
grid = GridMap(30, 25)
grid.add_box(10, 10, 3, 5)  # obstacle

# plan
start = (3, 3, 0)           # x, y, yaw
goal = (25, 20, 1.57)       # facing up

path = hybrid_astar(start, goal, grid, car)

# visualize
plot_result(grid, path, start, goal, car)
```

## Run

```bash
python motion_planning/hybrid_astar.py
```
