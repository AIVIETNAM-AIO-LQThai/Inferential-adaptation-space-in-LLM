import heapq
def dijk(adj, src):
    V = len(adj)
    pq = []
    dist = [float('inf')] * V
    dist[src] = 0
    heapq.heappush(pq, (src, dist[src]))

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v in adj[u]:
            if dist[u] + v[1] < dist[v]:
                dist[v] = dist[u] + v[1]
            heapq.heappush(pq, (v, dist[v]))

    return dist