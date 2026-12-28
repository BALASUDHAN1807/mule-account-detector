"""Describe each account's place in the money-flow network.

The network has one arrow for each pair of accounts where one paid the other in the days the model
sees. Laundering labels are never used.
"""

import duckdb
import igraph
import numpy as np

GRAPH_GROUPS = {
    # Money fanning in from many accounts, or out to many
    "fan": {
        "payers": "Number of accounts that paid it",
        "receivers": "Number of accounts it paid",
        "largest_payer_share": "Share of its payments in that came from one payer",
        "largest_receiver_share": "Share of its payments out that went to one receiver",
    },
    # Money coming back, or split up and gathered again
    "cycles": {
        "cycle_length": "Fewest payments for money to leave it and come back",
        "two_way_partners": "Accounts it both paid and was paid by",
        "shared_source": "Most of its payers that were all paid by one same account",
    },
    # How central it is
    "centrality": {
        "pagerank": "Share of the network's money flow that reaches it (1 is average)",
        "core": "How tightly connected its surroundings are",
        "receivers_two_steps": "Accounts that its receivers paid",
    },
    # What its direct partners do
    "partners": {
        "payer_fan_out": "Most accounts paid by any one of its payers",
        "receiver_fan_in": "Most payers of any one of its receivers",
    },
}
# Longer loops are ignored. On the train days one very large account joins most of them together, so
# they say more about that account than about the others in the loop.
LONGEST_CYCLE = 10

GRAPH_FEATURES = {name: text for group in GRAPH_GROUPS.values() for name, text in group.items()}


def _shortest_cycles(network: igraph.Graph) -> np.ndarray:
    """For each account, the fewest payments that lead back to it.

    0 means there is no way back within LONGEST_CYCLE payments.
    """
    lengths = np.zeros(network.vcount(), dtype=int)
    # Money can only come back inside a group where every account can reach every other.
    for members in network.connected_components("strong"):
        if len(members) < 2:
            continue
        group = network.induced_subgraph(members)
        steps = np.array(group.distances(mode="out"))
        starts, ends = np.array(group.get_edgelist()).T
        shortest = np.full(len(members), np.inf)
        np.minimum.at(shortest, starts, steps[ends, starts] + 1)
        # A subgraph keeps the accounts in the order of their numbers in the full network.
        lengths[np.sort(members)] = np.where(shortest <= LONGEST_CYCLE, shortest, 0)
    return lengths


def _add_network_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        CREATE OR REPLACE TEMP TABLE links AS
        SELECT from_id AS payer, to_id AS receiver, count(*) AS payments
        FROM seen WHERE from_id <> to_id GROUP BY ALL
    """)
    # igraph needs accounts numbered from 0.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE nodes AS
        SELECT id, row_number() OVER (ORDER BY id) - 1 AS node
        FROM (SELECT payer AS id FROM links UNION SELECT receiver FROM links)
    """)
    pairs = con.sql("""
        SELECT p.node AS payer, r.node AS receiver
        FROM links
        JOIN nodes p ON p.id = links.payer
        JOIN nodes r ON r.id = links.receiver
        ORDER BY ALL
    """).fetchnumpy()
    count = con.execute("SELECT count(*) FROM nodes").fetchall()[0][0]
    edges = np.column_stack([pairs["payer"], pairs["receiver"]])
    network = igraph.Graph(n=count, edges=edges, directed=True)

    measures = {
        "node": np.arange(count),
        "cycle_length": _shortest_cycles(network),
        # Multiplied by the number of accounts, so that networks of different sizes compare.
        "pagerank": np.array(network.pagerank()) * count,
        "core": np.array(network.coreness(mode="all")),
    }
    con.register("measures", measures)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE network AS
        SELECT id, nullif(cycle_length, 0) AS cycle_length, pagerank, core
        FROM measures JOIN nodes USING (node)
    """)
    con.unregister("measures")


def graph_features(con: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyRelation:
    """Return one row per account to score: its id, then the columns in GRAPH_FEATURES."""
    _add_network_tables(con)
    return con.sql(f"""
        WITH ins AS (
            SELECT receiver AS id, count(*) AS payers,
                max(payments) / sum(payments) AS largest_payer_share
            FROM links GROUP BY receiver),
        outs AS (
            SELECT payer AS id, count(*) AS receivers,
                max(payments) / sum(payments) AS largest_receiver_share
            FROM links GROUP BY payer),
        two_way AS (
            SELECT a.payer AS id, count(*) AS two_way_partners
            FROM links a JOIN links b ON a.payer = b.receiver AND a.receiver = b.payer
            GROUP BY a.payer),
        -- Every route of two payments that ends at a different account from where it began
        routes AS (
            SELECT a.payer AS first, a.receiver AS middle, b.receiver AS last
            FROM links a JOIN links b ON a.receiver = b.payer
            WHERE a.payer <> b.receiver),
        sources AS (
            SELECT last AS id, max(middles) AS shared_source
            FROM (SELECT last, first, count(*) AS middles FROM routes GROUP BY last, first)
            GROUP BY last),
        targets AS (
            SELECT first AS id, count(DISTINCT last) AS receivers_two_steps
            FROM routes GROUP BY first),
        payer_fans AS (
            SELECT receiver AS id, max(outs.receivers) AS payer_fan_out
            FROM links JOIN outs ON outs.id = links.payer GROUP BY receiver),
        receiver_fans AS (
            SELECT payer AS id, max(ins.payers) AS receiver_fan_in
            FROM links JOIN ins ON ins.id = links.receiver GROUP BY payer),
        complete AS (
            SELECT
                id, payers, largest_payer_share, largest_receiver_share,
                cycle_length, pagerank, core, payer_fan_out,
                coalesce(receivers, 0) AS receivers,
                coalesce(two_way_partners, 0) AS two_way_partners,
                coalesce(shared_source, 0) AS shared_source,
                coalesce(receivers_two_steps, 0) AS receivers_two_steps,
                coalesce(receiver_fan_in, 0) AS receiver_fan_in
            FROM accounts
            JOIN ins USING (id)
            JOIN network USING (id)
            JOIN payer_fans USING (id)
            LEFT JOIN outs USING (id)
            LEFT JOIN two_way USING (id)
            LEFT JOIN sources USING (id)
            LEFT JOIN targets USING (id)
            LEFT JOIN receiver_fans USING (id))
        SELECT id, {", ".join(GRAPH_FEATURES)} FROM complete
    """)
