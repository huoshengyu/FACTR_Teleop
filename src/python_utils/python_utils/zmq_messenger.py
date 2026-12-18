# ---------------------------------------------------------------------------
# FACTR: Force-Attending Curriculum Training for Contact-Rich Policy Learning
# https://arxiv.org/abs/2502.17432
# Copyright (c) 2025 Jason Jingzhou Liu and Yulong Li

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ---------------------------------------------------------------------------

import numpy as np
import threading
import zmq


class ZMQSubscriber:
    """
    Creates a thread that subscribes to a ZMQ publisher
    """
    def __init__(self, ip_address="tcp://192.168.1.3:2096", verbose=False):
        context = zmq.Context()
        self._sub_socket = context.socket(zmq.SUB)
        self._sub_socket.setsockopt(zmq.CONFLATE, False)
        self._sub_socket.connect(ip_address)
        self._sub_socket.setsockopt(zmq.SUBSCRIBE, b'')

        self._value = None
        self.verbose = verbose
        self.last_message = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._sub_socket.setsockopt(zmq.RCVTIMEO, 200)
        self._subscriber_thread = threading.Thread(target=self._update_value, daemon=True)
        self._subscriber_thread.start()

    @property
    def message(self):
        with self._lock:
            val = self._value.copy() if self._value is not None else None
        if val is None and self.verbose:
            print("The subscriber has not received a message")
        self.last_message = val
        return val

    def stop(self):
        self._stop_event.set()
        if self._subscriber_thread.is_alive():
            self._subscriber_thread.join(timeout=1.0)
        self._sub_socket.close()

    def _update_value(self):
        while not self._stop_event.is_set():
            try:
                message = self._sub_socket.recv()
                arr = np.frombuffer(message).astype(np.float32)
                with self._lock:
                    self._value = arr
            except zmq.Again:
                continue
            except zmq.ZMQError:
                break


class ZMQPublisher:
    """
    Creates a thread that publishes to a ZMQ subscriber
    """
    def __init__(self, ip_address="tcp://192.168.1.3:2096"):
        self._context = zmq.Context()
        self._pub_socket = self._context.socket(zmq.PUB)
        self._pub_socket.bind(ip_address)

        self.last_message = None

    def send_message(self, message):
        self.last_message = message
        self._pub_socket.send(message.astype(np.float64).tobytes())

    def close(self):
        if getattr(self, "_pub_socket", None) is not None:
            self._pub_socket.close(linger=0)
            self._pub_socket = None
        if getattr(self, "_context", None) is not None:
            self._context.term()
            self._context = None

    
