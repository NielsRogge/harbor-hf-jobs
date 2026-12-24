"""Both trace upload commands must confirm privacy before writing any files."""

import unittest
from unittest.mock import Mock, patch

from huggingface_hub import HfApi
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

from harbor_hf import live, upload
from harbor_hf.trace_dataset import ensure_private_dataset

REPO = "OpenEvals/test-traces"


class TraceDatasetTest(unittest.TestCase):
    def setUp(self):
        self.api = Mock(spec=HfApi)

    def test_existing_private_dataset_needs_only_visibility(self):
        self.api.repo_info.return_value.private = True
        ensure_private_dataset(self.api, REPO)
        self.api.repo_info.assert_called_once_with(REPO, repo_type="dataset", expand=["private"])
        self.api.repo_exists.assert_not_called()
        self.api.create_repo.assert_not_called()

    def test_requires_confirmed_private_dataset(self):
        for command in (live, upload):
            args = [command.__name__, "--job-dir", "unused", "--repo", REPO]
            with patch("sys.argv", args), patch.object(command, "HfApi", return_value=self.api):
                for private in (False, None):
                    self.api.repo_info.return_value.private = private
                    with self.assertRaisesRegex(SystemExit, "not confirmed private"):
                        command.main()
        self.api.create_repo.assert_not_called()
        self.api.create_commit.assert_not_called()
        self.api.list_repo_files.assert_not_called()

    def test_create_missing_dataset_privately(self):
        self.api.repo_info.side_effect = RepositoryNotFoundError("missing", response=Mock())
        ensure_private_dataset(self.api, REPO)
        self.api.create_repo.assert_called_once_with(REPO, repo_type="dataset", private=True, exist_ok=False)

    def test_access_and_network_errors_propagate(self):
        for error in (GatedRepoError("gated", response=Mock()), OSError("offline")):
            self.api.repo_info.side_effect = error
            with self.assertRaises(type(error)):
                ensure_private_dataset(self.api, REPO)
        self.api.create_repo.assert_not_called()
