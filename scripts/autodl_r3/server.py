import logging
import os
from pathlib import Path
import sys

import openpi.models.pi0 as pi0
from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training import config

expected = os.environ.get("OPENPI_EXPECTED_SOURCE_ROOT")
if expected and not Path(pi0.__file__).resolve().is_relative_to(Path(expected).resolve()):
    raise RuntimeError("policy server did not import the pinned source snapshot")

logging.basicConfig(level=logging.INFO)
p = policy_config.create_trained_policy(
    config.get_config(os.environ.get("OPENPI_POLICY_CONFIG", "pi0_libero_goal_verified_r3")), sys.argv[2]
)
WebsocketPolicyServer(
    policy=p, host="127.0.0.1", port=int(sys.argv[1]), metadata=p.metadata, ping_timeout=180
).serve_forever()
