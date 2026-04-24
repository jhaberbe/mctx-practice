import jax
import jax.numpy as jnp
import flax.linen as nn

class BoardStateEmbedding:
    """Creates an embedding of the current position"""

    def __init__(self, states: int = 11, hidden_size: int = 64):
        """Initialize peice embedding.

        Args:
            states (int, optional): Number of states (pieces). Defaults to 11.
            hidden_size (int, optional): Hidden dimension size. Defaults to 64.
        """
        # Network Parameters
        self._states = states
        self._hidden_size = hidden_size

        # Embedding Layer
        self.piece_embed = nn.Embed(self._states, features=hidden_size)
        self.piece_embed_params = self.piece_embed.init(jax.random.key(0), jnp.arange(self._states))

    def forward(self, pieces: jnp.array) -> jnp.array:
        """_summary_

        Args:
            pieces (jnp.array): Board state, should be flattened (Batch, board_size)

        Returns:
            jnp.array: Embedding of board state (Batch, board_size, hidden_size).
        """
        return self.piece_embed.apply(self.piece_embed_params, pieces)