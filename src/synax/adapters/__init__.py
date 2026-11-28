"""Protocol adapters -- translate Persona's own inference interface
(brains/inference_interface.py: tool-call decisions, token streaming,
cancellation) into the wire format a specific kind of external caller
expects. Adapters never execute tools and never decide anything
themselves; they only translate.
"""
