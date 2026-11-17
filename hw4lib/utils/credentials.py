"""Read API keys without writing them into the notebook."""
import os


def get_secret(name, required=True):
    """Return a secret from, in order: an environment variable, Kaggle Secrets,
    Colab Secrets, or a hidden prompt. The value is cached in os.environ for this
    session only and is never printed.

    On Kaggle: Add-ons -> Secrets -> add the label (e.g. WANDB_API_KEY) and tick
    "Attach to notebook".
    """
    value = os.environ.get(name)
    if not value:
        try:
            from kaggle_secrets import UserSecretsClient
            value = UserSecretsClient().get_secret(name)
        except Exception:  # not on Kaggle, or secret missing / not attached
            value = None
    if not value:
        try:
            from google.colab import userdata
            value = userdata.get(name)
        except Exception:  # not on Colab, or secret missing / access not granted
            value = None
    if not value and required:
        try:
            import getpass
            value = getpass.getpass(f"{name} (input hidden): ")
        except Exception:
            value = None
    value = (value or "").strip()
    if not value:
        if required:
            raise RuntimeError(f"Secret {name} not found. On Kaggle, add it under Add-ons -> Secrets "
                               "and attach it to this notebook.")
        return None
    os.environ[name] = value
    return value
