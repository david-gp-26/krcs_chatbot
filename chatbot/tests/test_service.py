import pytest

pytest.importorskip("bentoml")


def test_bentoml_service_mounts_the_api_at_the_root():
    from krcs_chatbot.api import app
    from krcs_chatbot.service import ChatbotService

    mounts = ChatbotService.mount_apps
    assert len(mounts) == 1
    mounted_app, path, _ = mounts[0]
    assert mounted_app is app
    assert path == "/"
    assert ChatbotService.config["workers"] == 1

