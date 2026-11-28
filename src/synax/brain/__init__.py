"""The mind's state, living next to the model on the GPU box.

store   the verbatim conversation log (+ embeddings) and B's two boards
embed   the local embedder (a small GPU model, or a hash fallback)
bmind   B's memory loop: searches the store for the live conversation and
        writes what it finds into B's OWN region of shared attention (never
        into L's prompt), and edits the boards after each turn
"""
