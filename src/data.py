import pgx
import jraph
import jax.numpy as jnp

import model


import jax.numpy as jnp
import jraph


class FullyConnectedGraphProducer:

    @staticmethod
    def build_graphs(state):
        """
        Builds a batched jraph.GraphsTuple from a batch of chess states.

        Returns
        -------
        graph.nodes:
            dict with:
                piece:  shape (B * 64,)
                square: shape (B * 64,)

        graph.globals:
            dict of graph-level features, each shape (B,)

        graph.senders / graph.receivers:
            flattened edge indices over all B graphs
        """

        observation = state.observation

        # Pieces: shape (B, 8, 8, 11) -> (B, 64)
        pieces = observation[:, :, :, :11].argmax(axis=-1).reshape(-1, 64)

        # Graph-level features: each shape (B,)
        side_to_move = observation[:, :, :, 112].reshape(-1, 64).max(axis=1)
        total_number_of_moves = observation[:, :, :, 113].reshape(-1, 64).max(axis=1)
        white_able_to_castle = observation[:, :, :, 114].reshape(-1, 64).max(axis=1)
        black_able_to_castle = observation[:, :, :, 115].reshape(-1, 64).max(axis=1)

        B, N = pieces.shape

        # Fully connected edges within a single graph.
        # Includes self-edges. For chess squares, this gives 64 * 64 edges.
        base_senders = jnp.repeat(jnp.arange(N), N)
        base_receivers = jnp.tile(jnp.arange(N), N)
        E = N * N

        # Repeat edge pattern for each graph in the batch.
        senders = jnp.tile(base_senders, B)
        receivers = jnp.tile(base_receivers, B)

        # Offset each graph's node indices into the flattened node array.
        offsets = jnp.repeat(jnp.arange(B) * N, E)
        senders = senders + offsets
        receivers = receivers + offsets

        # Node-level square IDs: 0..63 repeated once per graph.
        squares = jnp.tile(jnp.arange(N), B)

        nodes = {
            "piece": pieces.reshape(-1).astype(jnp.int32),
            "square": squares.astype(jnp.int32),
        }

        globals_ = {
            "side_to_move": side_to_move,
            "total_number_of_moves": total_number_of_moves,
            "white_able_to_castle": white_able_to_castle,
            "black_able_to_castle": black_able_to_castle,
            "batch": jnp.arange(squares.shape[0]) // 64,
        }

        n_node = jnp.full((B,), N, dtype=jnp.int32)
        n_edge = jnp.full((B,), E, dtype=jnp.int32)

        return jraph.GraphsTuple(
            nodes=nodes,
            edges=None,
            senders=senders.astype(jnp.int32),
            receivers=receivers.astype(jnp.int32),
            n_node=n_node,
            n_edge=n_edge,
            globals=globals_,
        )