import pgx
import jraph
import jax.numpy as jnp

import model


class FullyConnectedGraphProducer:

    @staticmethod
    def build_graphs(state: pgx.chess.State):
        """
        x: int array of shape (B, N) representing node IDs or categories
        globals: dict of global features (batched or scalar)
        """
        pieces = state.observation[:,:,:,:11].argmax(3).reshape(-1, 64)
        side_to_move = state.observation[:,:,:,112].reshape(-1, 64).max(axis=1)
        total_number_of_moves = state.observation[:,:,:,113].reshape(-1, 64).max(axis=1)
        white_able_to_castle = state.observation[:,:,:,114].reshape(-1, 64).max(axis=1)
        black_able_to_castle = state.observation[:,:,:,115].reshape(-1, 64).max(axis=1)

        globals = {
            "side_to_move": side_to_move,
            "total_number_of_moves": total_number_of_moves,
            "white_able_to_castle": white_able_to_castle,
            "black_able_to_castle": black_able_to_castle
        }

        B, N = pieces.shape
        nodes = pieces  # shape (B, N)

        # Fully connected edges within each graph
        senders = jnp.repeat(jnp.arange(N), N)   # (N*N,)
        receivers = jnp.tile(jnp.arange(N), N)   # (N*N,)
        E = N * N

        # Repeat for batch dimension
        senders = jnp.tile(senders, B)
        receivers = jnp.tile(receivers, B)

        # Offset node indices per graph in batch
        offsets = jnp.repeat(jnp.arange(B) * N, E)
        senders = senders + offsets
        receivers = receivers + offsets

        # Graph bookkeeping
        n_node = jnp.full((B,), N)
        n_edge = jnp.full((B,), E)

        # Ensure globals are arrays with batch dimension if needed
        globals = dict(globals)  # avoid mutating input
        globals["batch"] = jnp.arange(B)
        globals["square"] = jnp.arange(B) % 64

        return jraph.GraphsTuple(
            nodes=nodes,
            edges=None,
            senders=senders,
            receivers=receivers,
            n_node=n_node,
            n_edge=n_edge,
            globals=globals,
        )