import os

def ensure_directories():
    """Ensures that vital runtime directory paths exist."""
    directories = ['models', 'results', 'data']
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)