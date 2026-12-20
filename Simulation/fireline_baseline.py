# pyrefly: ignore[missing-import]
import matplotlib.pyplot as plt
# pyrefly: ignore[missing-import]
import numpy as np

# Assuming 'grid' already has your single spark (1) from your previous script
# If testing alone, uncomment the two lines below:
grid = np.zeros((64, 64), dtype=int)
grid[32, 32] = 1

rng = np.random.default_rng(42)

# Run for 30 ticks (30 × 10 minutes = 5 hours)
for tick in range(1, 31):
    nxt = grid.copy()
    burning_r, burning_c = np.where(grid == 1)

    for r, c in zip(burning_r, burning_c):
        nxt[r, c] = 2  # becomes burned (black)
        # Check 4 neighbors: up, down, left, right
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 64 and 0 <= nc < 64 and grid[nr, nc] == 0:
                if rng.random() < 0.45:  # 45% chance to catch fire
                    nxt[nr, nc] = 1

    grid = nxt
    burned_count = np.sum(grid == 2)
    print(f"Tick {tick:2d} ({tick*10:3d} min) -> Burned cells: {burned_count}")

# Draw the final result on screen
# 0 = Green (safe), 1 = Red (burning), 2 = Black (burned)
colors = plt.matplotlib.colors.ListedColormap(["green", "red", "black"])
plt.imshow(grid, cmap=colors, vmin=0, vmax=2)
plt.title("After 5 Hours (No Firefighters - Baseline)")
plt.xlabel("Column (West -> East)")
plt.ylabel("Row (North -> South)")
plt.show()