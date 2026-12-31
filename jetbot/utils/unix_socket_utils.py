import json
import os
import queue
import socket
import socketserver
import time
from socketserver import ThreadingMixIn
from urllib.parse import urlparse
import threading
import logging

# Thread-safe queue to pass received data from the socket thread to your main script
APP_HOST = os.getenv("APP_HOST", "unix:///sockets/app.sock")
LOG_PATH = os.getenv("LOG_PATH", "/var/log/cuterbot/display.log")

REQUEST = "request"
SESSION_REQ = 11
DATA_REQ = 12

ACKNOWLEDGE = "acknowledge"
SESSION_ACK = 21
DATA_ACK = 21

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s %(message)s',
                     handlers = [
                         logging.FileHandler(LOG_PATH, encoding="utf-8"),])
#                         logging.StreamHandler(),
#                     ],)

class UnixSocketServer:
    def __init__(self):
        self.parsed = urlparse(APP_HOST)
        self.scheme = self.parsed.scheme
        self.socket_path = self.parsed.path     # Extracts "/sockets/app.sock"
        self.hostname = self.parsed.hostname
        self.port = self.parsed.port
        self.data_queue = queue.Queue()
        self.recv_info = None
        self.conn = None
        self.client = None
        self.request_info = None
        self.ack_info = None
        self.acknowledge = None
        self.listener_thread = None
        self.recv_threading = None
        self.send_thread = None
        self.server = None
        self.server_setup()
        self.client = None
        self.setup_client()

    def server_setup(self):
        # socket_path = "/sockets/app.sock"
        if self.scheme == "unix":
            if os.path.exists(self.socket_path):
                os.remove(self.socket_path)
            self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.server.bind(self.socket_path)
            os.chmod(self.socket_path, 0o666)
            print("[Main Receiver Thread] Receiver Socket is setup on", self.socket_path)
            logger.info(f"[Main Receiver Thread] Receiver Socket is setup on {self.socket_path}")

        else:
            self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server.bind((self.hostname, self.port))


    def setup_session(self, request=False):
        self.start_recv()
        n = 0
        if request:
            self.request_info = {REQUEST: SESSION_REQ}
            self.request()

        while True:
            if self.recv_info:
                if REQUEST in list(self.recv_info.keys()) and self.recv_info[REQUEST] == SESSION_REQ:
                    self.acknowledge({ACKNOWLEDGE: SESSION_ACK})
                elif ACKNOWLEDGE in list(self.recv_info.keys()) and self.recv_info[ACKNOWLEDGE] == SESSION_ACK:
                    print("[Session Setup] Session setup finished!")
                    logger.info("[Session Setup] Session setup finished!")
                    break

            time.sleep(1)

            if request:     # try request 10 times
                n += 1
                if  n>= 10:
                    print(f"Session setup request tries for {n} times failed!")
                    logger.debug(f"[Session Setup] Session setup request tries for {n} times failed!")
                    break

    def stop_session(self):
        # self.send_handle_threading.join()
        self.send_threading.join()
        self.recv_threading.join()
        self.conn.close()

    def start_recv(self, *args, **kwargs):
        # socket_path = "/sockets/app.sock"
        # 1. Start the socket server in a background daemon thread
        self.recv_threading = threading.Thread(target=self.recv_server_worker, daemon=True)
        self.recv_threading.start()
        # self.listener_thread.join()

        # 2. Your main script continues running immediately without halting!
        print("[Main Receiver Thread] Background receiver Started! Doing other work right away...")
        logger.info("[Main Receiver Thread] Background receiver Started! Doing other work right away...")


    def recv_server_worker(self):
        # socket_path = "/sockets/app.sock"
        """
        if self.scheme == "unix":
            if os.path.exists(self.socket_path):
                os.remove(self.socket_path)
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(self.socket_path)
            os.chmod(self.socket_path, 0o666)
            print("[Main Receiver Thread] Receiver Socket is setup on", self.socket_path)
            logger.info(f"[Main Receiver Thread] Receiver Socket is setup on {self.socket_path}")
        else:
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.bind((self.hostname, self.port))
        """

        self.server.listen(5)
        print(f"[Main Receiver Thread] Receiver is Listening on {self.socket_path}...")
        logger.info(f"[Main Receiver Thread] Receiver is Listening on {self.socket_path}...")

        while True:
            # Freezes ONLY this background thread until a sender connects; server.accept() is a blocking call by default,
            # execution pauses on that line until an incoming connection arrives.
            _conn, _ = self.server.accept() # wait and accept() always returns a 2-item tuple: (client_socket, client_address)
            # Spawn a quick handler thread so multiple senders don't block each other either
            self.recv_handle_threading = threading.Thread(target=self.handle_client_recv, args=(_conn,), daemon=True)
            self.recv_handle_threading.start()
            self.recv_handle_threading.join()


    def handle_client_recv(self, _conn):
        """Reads one complete JSON message from a connected client."""
        try:
            with _conn.makefile("r", encoding="utf-8") as f:
                for line in f:
                    _info = json.loads(line)
                    self.data_queue.put(_info)
                # if self.data_queue:
                logger.info(f"[Main Receiver Thread] Raw Data is received : {self.recv_info}")
                print(f"[Main Receiver Thread] Raw Data is received: {self.recv_info}")

        except (OSError, json.JSONDecodeError) as e:
            # Safely ignore abrupt disconnects when sender closes the socket
            logger.error(f"[Main Receiver Thread] Receieving data failed: {e}")
            pass

        finally:
            _conn.close()

        while True:
            # Check if new float data arrived from the background thread (non-blocking)
            try:
                self.recv_info = self.data_queue.get_nowait()
            except queue.Empty:
                break

        # Simulate your main script doing other tasks
        # print("[Main Receiver Thread] Running main task...")
        # if _received:
        logger.info(f"[Main Receiver Thread] New info is received for next Processing: {self.recv_info}")
        print("[Main Receiver Thread] New info is received for next Processing:", self.recv_info)
            # time.sleep(1)
        #    _received = False

    def setup_client(self):
        if self.scheme == "unix":
            while not os.path.exists(self.socket_path):
                logger.error(f"[Main Send Thread] Unix Socket does not exits, Recheck in 0.5 seconds...")
                print(f"[Main Send Thread] Unix Socket does not exits, Recheck in 0.5 seconds...")
                time.sleep(0.5)
        n = 0
        while True:

            if n >= 10:
                logger.error(f"[Main Send Thread] Creating Client tries {n} failed tries")
                print(f"[Main Send Thread] Creating Client tries {n} failed ")
                break

            n += 1
            try:
                if self.scheme == "unix":
                    self.client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    self.client.connect(self.socket_path)  # Connects to "/sockets/app.sock"
                    logger.error(f"[Main Send Thread] Connect to {self.socket_path}")
                    print(f"[Main Send Thread] Connect to {self.socket_path}")

                else:
                    self.client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    self.client.connect((self.hostname, self.port))
                    logger.info(f"[Main Send Thread] Connected to {self.hostname}:{self.port}")

            except (socket.error, FileNotFoundError, ConnectionRefusedError) as e:
                logger.error(f"[Main Send Thread] Creat Client failed: {e}. Retrying in 2 seconds...")
                print(f"[Main Send Thread] Creat Client failed: {e}. Retrying in 2 seconds...")
                pass

            finally:
                time.sleep(2)


    def start_send(self, out_data):
        #socket_path = "/sockets/app.sock"
        self.send_threading = threading.Thread(target=self.send_server_worker, args=(out_data,), daemon=True)
        self.send_threading.start()

    def send_server_worker(self, out_data):
        # Wait for the socket file to be created by the receiver container
        #if self.scheme == "unix":
        #    while not os.path.exists(self.socket_path):
        #        time.sleep(0.5)

        while True:
            try:
                """
                if self.scheme == "unix":
                    _client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    _client.connect(self.socket_path)  # Connects to "/sockets/app.sock"
                    logger.error(f"[Main Send Thread] Connect to {self.socket_path}")
                    print(f"[Main Send Thread] Connect to {self.socket_path}")

                else:
                    _client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    _client.connect((self.hostname, self.port))
                    logger.info(f"[Main Send Thread] Connected to {self.hostname}:{self.port}")
                 """
                self.send_handle_threading = threading.Thread(target=self.handle_client_send, args=(out_data,), daemon=True)
                self.send_handle_threading.start()
                # 3. Wait here until the sender thread exits (e.g., on disconnect)
                self.send_handle_threading.join()

           # except (socket.error, FileNotFoundError, ConnectionRefusedError) as e:
           #     logger.error(f"[Main Send Thread] Connection failed: {e}. Retrying in 2 seconds...")
           #     print(f"[Main Send Thread] Connection failed: {e}. Retrying in 0.2 seconds...")

            finally:
                time.sleep(2)
                """
                if _client:
                    try:
                        _client.close()
                    except OSError:
                        pass
                """



    def handle_client_send(self, out_data,):
        try:
            logger.error(f"[Main Send Thread] The data to be sent {out_data}")
            print(f"[Main Send Thread] The data to be sent {out_data}")
            # for list of float data, e.g.  floats = [3.14, 2.718, 1.618, 99.95]
            payload = (json.dumps(out_data) + "\n").encode("utf-8")
            # payload = (json.dumps(out_data) + "\n").encode("utf-8")
            self.client.sendall(payload)
            # self.client.close()

        except (OSError, json.JSONDecodeError) as e:
            logger.error(f"[Main Send Thread] Sending data failed: {e}")
            pass


    def request(self):
        self.start_send(self.request_info)


    def acknowledge(self):
        self.start_send(self.ack_info)


