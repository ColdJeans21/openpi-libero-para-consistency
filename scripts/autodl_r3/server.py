import logging
import sys

from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training import config

logging.basicConfig(level=logging.INFO)
p = policy_config.create_trained_policy(config.get_config("pi0_libero_goal_verified_r3"), sys.argv[2])
WebsocketPolicyServer(
    policy=p, host="127.0.0.1", port=int(sys.argv[1]), metadata=p.metadata, ping_timeout=180
).serve_forever()
