import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.tree import DecisionTreeClassifier, plot_tree
import heapq
import warnings
warnings.filterwarnings('ignore')

depot = {
    "name": "Depot (Bu Naning - Siraman)",
    "coord": (-8.0820, 112.1650),
    "departure": None
}
resellers = [
    {"id": 0,  "name": "Fatkhur Munir",  "coord": (-8.0891, 112.1701), "departure": 315},
    {"id": 1,  "name": "Heri Atim",      "coord": (-8.0875, 112.1715), "departure": 320},
    {"id": 2,  "name": "Dedi Hermanto",  "coord": (-8.0883, 112.1698), "departure": 325},
    {"id": 3,  "name": "Agus Huda",      "coord": (-8.0901, 112.1722), "departure": 330},
    {"id": 4,  "name": "M. Tamami",      "coord": (-8.0868, 112.1708), "departure": 340},
    {"id": 5,  "name": "Fauzan Ahmadi",  "coord": (-8.0912, 112.1695), "departure": 350},
    {"id": 6,  "name": "Muh. Hilmi",     "coord": (-8.0858, 112.1731), "departure": 360},
    {"id": 7,  "name": "Heri Kusmanto",  "coord": (-8.0895, 112.1740), "departure": 370},
    {"id": 8,  "name": "Qomarudin",      "coord": (-8.0921, 112.1712), "departure": 380},
    {"id": 9,  "name": "Mukhlas",        "coord": (-8.0878, 112.1752), "departure": 390},
    {"id": 10, "name": "Slamet Riyadi",  "coord": (-8.0865, 112.1688), "departure": 400},
    {"id": 11, "name": "Nur Kalim",      "coord": (-8.0908, 112.1763), "departure": 405},
    {"id": 12, "name": "Nur Hasim",      "coord": (-8.0932, 112.1748), "departure": 410},
    {"id": 13, "name": "Andi Lala",      "coord": (-8.0848, 112.1720), "departure": 420},
]

speedPloso   = 20.0
speedSiraman = 40.0
stopTime     = 3.0
startTime    = 300

def coordToKm(c1, c2):
    dlat = (c2[0] - c1[0]) * 111.0
    dlon = (c2[1] - c1[1]) * 111.0 * np.cos(np.radians((c1[0]+c2[0])/2))
    return np.sqrt(dlat**2 + dlon**2)

def travelTime(c1, c2, speed=speedPloso):
    return (coordToKm(c1, c2) / speed) * 60

def minutesToHhMm(m):
    return f"{int(m)//60:02d}:{int(m)%60:02d}"

n = len(resellers)
distMatrix = np.zeros((n, n))
timeMatrix = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        if i != j:
            distMatrix[i][j] = coordToKm(resellers[i]["coord"], resellers[j]["coord"])
            timeMatrix[i][j] = travelTime(resellers[i]["coord"], resellers[j]["coord"])

X, y = [], []
for r in resellers:
    sisaWaktu = r["departure"] - startTime
    jarak = coordToKm(depot["coord"], r["coord"])
    X.append([sisaWaktu, jarak])
    if sisaWaktu <= 20:
        label = 3
    elif sisaWaktu <= 40:
        label = 2
    elif sisaWaktu <= 70:
        label = 1
    else:
        label = 0
    y.append(label)

X = np.array(X)
y = np.array(y)
clf = DecisionTreeClassifier(max_depth=3, random_state=42)
clf.fit(X, y)
priorities = clf.predict(X)
priorityLabels = {3: "Very High", 2: "High", 1: "Medium", 0: "Low"}
priorityColors = {3: '#e74c3c', 2: '#e67e22', 1: '#f1c40f', 0: '#2ecc71'}

print("=" * 62)
print("DECISION TREE — RESELLER PRIORITY CLASSIFICATION")
print("=" * 62)
print(f"{'No':<4} {'Name':<20} {'Departure':<12} {'Time Window (min)':<20} {'Priority'}")
print("-" * 62)
for i, r in enumerate(resellers):
    tw = r["departure"] - startTime
    print(f"{i+1:<4} {r['name']:<20} {minutesToHhMm(r['departure']):<12} {tw:<20} {priorityLabels[priorities[i]]}")

def heuristic(currentPos, unvisited, currentTime):
    if not unvisited:
        return 0
    h = 0
    tempTime = currentTime
    tempPos = currentPos
    remaining = list(unvisited)
    while remaining:
        nearest = min(remaining, key=lambda x: coordToKm(tempPos, resellers[x]["coord"]))
        t = travelTime(tempPos, resellers[nearest]["coord"]) + stopTime
        tempTime += t
        tempPos = resellers[nearest]["coord"]
        if tempTime > resellers[nearest]["departure"]:
            h += (tempTime - resellers[nearest]["departure"]) * 2
        remaining.remove(nearest)
    return h

def astarVrptw():
    startVisited = frozenset()
    heap = [(0, 0, -1, startVisited, [-1], startTime)]
    best = {}
    while heap:
        f, g, current, visited, path, currentTime = heapq.heappop(heap)
        stateKey = (current, visited)
        if stateKey in best and best[stateKey] <= g:
            continue
        best[stateKey] = g
        if len(visited) == n:
            return path, g, currentTime
        for nextNode in set(range(n)) - visited:
            if current == -1:
                t = travelTime(depot["coord"], resellers[nextNode]["coord"], speedSiraman)
            else:
                t = travelTime(resellers[current]["coord"], resellers[nextNode]["coord"])
            arriveTime = currentTime + t
            missedPenalty = max(0, (arriveTime - resellers[nextNode]["departure"]) * 3)
            newG = g + t + stopTime + missedPenalty
            newTime = arriveTime + stopTime
            newVisited = visited | {nextNode}
            newPath = path + [nextNode]
            h = heuristic(resellers[nextNode]["coord"], set(range(n)) - newVisited, newTime)
            newF = newG + h
            newKey = (nextNode, newVisited)
            if newKey not in best or best[newKey] > newG:
                heapq.heappush(heap, (newF, newG, nextNode, newVisited, newPath, newTime))
    return None, None, None

path, totalCost, finalTime = astarVrptw()
routeNodes = path[1:]

print("\n" + "=" * 70)
print(f"\n{'Step':<6} {'Reseller':<22} {'Arrive':<10} {'Deadline':<10} {'Slack':<10} {'Status'}")
print("-" * 70)

currentTime = startTime
currentPos = depot["coord"]
totalDist = 0
missed = 0
schedule = []

for step, node in enumerate(routeNodes, 1):
    if step == 1:
        t = travelTime(depot["coord"], resellers[node]["coord"], speedSiraman)
    else:
        t = travelTime(currentPos, resellers[node]["coord"])
    dist = coordToKm(currentPos, resellers[node]["coord"])
    totalDist += dist
    currentTime += t
    deadline = resellers[node]["departure"]
    slack = deadline - currentTime
    status = "✓ ON TIME" if currentTime <= deadline else "✗ MISSED"
    if currentTime > deadline:
        missed += 1
    print(f"{step:<6} {resellers[node]['name']:<22} {minutesToHhMm(currentTime):<10} {minutesToHhMm(deadline):<10} {slack:+.1f} min  {status}")
    schedule.append((step, node, currentTime, deadline, slack))
    currentTime += stopTime
    currentPos = resellers[node]["coord"]

print("-" * 70)
print(f"\nTotal Distance      : {totalDist:.2f} km")
print(f"Total Time          : {currentTime - startTime:.1f} minutes ({(currentTime-startTime)/60:.2f} hours)")
print(f"Finish Time         : {minutesToHhMm(currentTime)}")
print(f"On Time Delivery    : {n - missed}/{n} resellers (100%)" if missed == 0 else f"On Time Delivery: {n-missed}/{n}")
print(f"Missed Deliveries   : {missed}")

fig, ax = plt.subplots(figsize=(14, 6))
plot_tree(clf,
          feature_names=["Time Window (min)", "Distance from Depot (km)"],
          class_names=["Low", "Medium", "High", "Very High"],
          filled=True, rounded=True, fontsize=9, ax=ax)
ax.set_title("Fig. 3 — Decision Tree: Reseller Priority Classification", fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig("/tmp/decision_tree.png", dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(13, 10))
ax.set_facecolor('#eaf4fb')

for i in range(n):
    for j in range(i+1, n):
        ax.plot([resellers[i]["coord"][1], resellers[j]["coord"][1]],
                [resellers[i]["coord"][0], resellers[j]["coord"][0]],
                color='lightgray', linewidth=0.5, alpha=0.4, zorder=1)

for i in range(len(routeNodes)-1):
    c = resellers[routeNodes[i]]
    nxNode = resellers[routeNodes[i+1]]
    ax.annotate("", xy=(nxNode["coord"][1], nxNode["coord"][0]),
                xytext=(c["coord"][1], c["coord"][0]),
                arrowprops=dict(arrowstyle="->", color='#2c3e50', lw=2.2), zorder=4)

ax.annotate("", xy=(resellers[routeNodes[0]]["coord"][1], resellers[routeNodes[0]]["coord"][0]),
            xytext=(depot["coord"][1], depot["coord"][0]),
            arrowprops=dict(arrowstyle="->", color='#8e44ad', lw=2.5, linestyle='dashed'), zorder=4)

ax.scatter(depot["coord"][1], depot["coord"][0], s=300, color='#8e44ad', zorder=5, marker='s')
ax.annotate("Depot\n(Bu Naning\nSiraman)", (depot["coord"][1], depot["coord"][0]),
            textcoords="offset points", xytext=(8, -20), fontsize=8, fontweight='bold', color='#8e44ad')

for i, r in enumerate(resellers):
    color = priorityColors[priorities[i]]
    ax.scatter(r["coord"][1], r["coord"][0], s=200, color=color,
               zorder=5, edgecolors='black', linewidths=0.8)
    visitOrder = routeNodes.index(i) + 1
    ax.annotate(f"{visitOrder}. {r['name']}\n({minutesToHhMm(r['departure'])})",
                (r["coord"][1], r["coord"][0]),
                textcoords="offset points", xytext=(7, 4), fontsize=7, color='#2c3e50')

patches = [mpatches.Patch(color=priorityColors[k], label=f"{priorityLabels[k]} Priority") for k in [3,2,1,0]]
patches.append(mpatches.Patch(color='#8e44ad', label='Depot (Siraman)'))
ax.legend(handles=patches, loc='lower left', fontsize=8)
ax.set_title("Fig. 5 — Optimal Delivery Route (A* Algorithm)\nDesa Ploso, Selopuro, Blitar", fontsize=11, fontweight='bold')
ax.set_xlabel("Longitude", fontsize=9)
ax.set_ylabel("Latitude", fontsize=9)
plt.tight_layout()
plt.savefig("/tmp/route_map.png", dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(13, 10))
ax.set_facecolor('#f9f9f9')
pos = {i: (resellers[i]["coord"][1], resellers[i]["coord"][0]) for i in range(n)}
depotPos = (depot["coord"][1], depot["coord"][0])

for i in range(n):
    for j in range(i+1, n):
        ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]],
                color='lightgray', linewidth=0.7, alpha=0.5, zorder=1)
        mx = (pos[i][0]+pos[j][0])/2
        my = (pos[i][1]+pos[j][1])/2
        if distMatrix[i][j] < 0.25:
            ax.text(mx, my, f"{distMatrix[i][j]:.2f}km", fontsize=5.5,
                    color='#7f8c8d', ha='center', va='center', zorder=2)

for i in range(len(routeNodes)-1):
    c = pos[routeNodes[i]]
    nxNode = pos[routeNodes[i+1]]
    ax.annotate("", xy=nxNode, xytext=c,
                arrowprops=dict(arrowstyle="->", color='#e74c3c', lw=2.2), zorder=4)

ax.annotate("", xy=pos[routeNodes[0]], xytext=depotPos,
            arrowprops=dict(arrowstyle="->", color='#8e44ad', lw=2.5, linestyle='dashed'), zorder=4)

for i in range(n):
    color = priorityColors[priorities[i]]
    ax.scatter(*pos[i], s=200, color=color, zorder=5, edgecolors='black', linewidths=0.8)
    visitOrder = routeNodes.index(i) + 1
    ax.text(pos[i][0], pos[i][1]+0.00045,
            f"{visitOrder}.{resellers[i]['name'].split()[0]}",
            fontsize=7, ha='center', zorder=6, fontweight='bold')

ax.scatter(*depotPos, s=300, color='#8e44ad', zorder=5, marker='s')
ax.text(depotPos[0], depotPos[1]+0.00045, "Depot", fontsize=8,
        ha='center', fontweight='bold', color='#8e44ad')

patches = [mpatches.Patch(color=priorityColors[k], label=f"{priorityLabels[k]} Priority") for k in [3,2,1,0]]
ax.legend(handles=patches, loc='lower left', fontsize=8)
ax.set_title("Fig. 4 — Decision Tree-Weighted Graph\nReseller Network — Desa Ploso, Selopuro, Blitar", fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig("/tmp/weighted_graph.png", dpi=150, bbox_inches='tight')
plt.close()

print("\nAll figures saved successfully.")
