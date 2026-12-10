import launch


def ensure_dependencies():
    if not launch.is_installed("einops"):
        launch.run_pip("install einops", "requirements for sd-forge-neo-wan5b (einops)")


ensure_dependencies()
