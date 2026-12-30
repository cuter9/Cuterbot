import json
import os
import queue
import socket
import socketserver
import time
from socketserver import ThreadingMixIn
from urllib.parse import urlparse
import threading

# Thread-safe queue to pass received data from the socket thread to your main script
APP_HOST = os.getenv("APP_HOST", "unix:///sockets/app.sock")

REQUEST = "request"
SESSION_REQ = 11
DATA_REQ = 12

ACKNOWLEDGE = "acknowledge"
SESSION_ACK = 21
DATA_ACK = 21

class UnixSocketServer:
    def __init__(self):
        self.parsed = urlparse(APP_HOST)
        self.scheme = self.parsed.scheme
        self.socket_path = self.parsed.path  # Extracts "/sockets/app.sock"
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
                    print("Session setup finished!")
                    break
            time.sleep(1)

            if request:     # try request n times
                n += 1
                if  n>= 10:
                    print(f"Session request try for {n} times failed!")
                    break

    def stop_session(self):
        self.listener_thread.stop()
        self.recv_threading.stop()
        self.conn.close()
        self.send_thread.stop()

    def start_recv(self, *args, **kwargs):
        # socket_path = "/sockets/app.sock"
        # 1. Start the socket server in a background daemon thread
        self.listener_thread = threading.Thread(target=self.recv_server_worker, daemon=True)
        self.listener_thread.start()

        # 2. Your main script continues running immediately without halting!
        print("[Main Thread] Doing other work right away...")
        """
        while True:
            # Check if new float data arrived from the background thread (non-blocking)
            try:
                self.recv_info = self.data_queue.get_nowait()
                print("[Main Thread] Processing new info:", self.recv_info)

            except queue.Empty:
                pass

            # Simulate your main script doing other tasks
            print("[Main Thread] Running main task...")
            time.sleep(1)
            """

    def handle_client_recv(self):
        """Reads one complete JSON message from a connected client."""
        try:
            with self.conn.makefile("r", encoding="utf-8") as f:
                for line in f:
                    _info = json.loads(line)
                    self.data_queue.put(_info)
        finally:
            self.conn.close()

        while True:
            # Check if new float data arrived from the background thread (non-blocking)
            try:
                self.recv_info = self.data_queue.get_nowait()
                print("[Main Thread] Processing new info:", self.recv_info)
            except queue.Empty:
                pass

            # Simulate your main script doing other tasks
            print("[Main Thread] Running main task...")
            # time.sleep(1)

    def recv_server_worker(self):
        # socket_path = "/sockets/app.sock"
        if self.scheme == "unix":
            if os.path.exists(self.socket_path):
                os.remove(self.socket_path)
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(self.socket_path)
            os.chmod(self.socket_path, 0o666)
            print("Listening on", self.socket_path)
        else:
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.bind((self.hostname, self.port))

        """
        # Remove the socket file if it already exists from a previous run
        if os.path.exists(socket_path):
          os.remove(socket_path)
    
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(socket_path)
        # Ensure permissions allow other containers/users to write to it
        os.chmod(socket_path, 0o666)
        """
        server.listen(5)
        print(f"[Background Thread] Listening on {self.socket_path}...")
        # raw_data = []
        while True:
            # Freezes ONLY this background thread until a sender connects
            self.conn, _ = server.accept() # wait and accept() always returns a 2-item tuple: (client_socket, client_address)
            # Spawn a quick handler thread so multiple senders don't block each other either
            self.recv_threading = threading.Thread(target=self.handle_client_recv, daemon=True)
            self.recv_threading.start()

            """
            raw_data.append(server.recv(4096))
          
            if raw_data:  # Sender closed the connection; all data has arrived
            raw_data.append(raw_data)
            if raw_data:
                b"".join(raw_data).decode("utf-8")
                for line in raw_data.splitlines():
                    data = json.loads(line)  # Back to a Python list of floats
                    print(data)
            conn.close()
            """

    def start_send(self, out_data):
        #socket_path = "/sockets/app.sock"
        listener_thread = threading.Thread(
            target=self.send_server_worker, args=(out_data,), daemon=True
        )
        listener_thread.start()

    def handle_client_send(self, out_data):
        # for list of float data, e.g.  floats = [3.14, 2.718, 1.618, 99.95]
        payload = (json.dumps(out_data) + "\n").encode("utf-8")
        # payload = (json.dumps(out_data) + "\n").encode("utf-8")
        self.client.sendall(payload)
        self.client.close()

    def send_server_worker(self, out_data):
        # Wait for the socket file to be created by the receiver container
        if self.scheme == "unix":
            while not os.path.exists(self.socket_path):
                time.sleep(0.5)

        while True:
            if self.scheme == "unix":
                self.client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.client.connect(self.socket_path)  # Connects to "/sockets/app.sock"
            else:
                self.client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.client.connect((self.hostname, self.port))

            self.send_thread = threading.Thread(target=self.handle_client_send, args=(out_data,), daemon=True)
            self.send_thread.start()

            """
            # Wait briefly for the receiver container to create the socket file
            while not os.path.exists(socket_path):
                time.sleep(0.5)
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.connect(socket_path)
            """

    def request(self):
        self.start_send(self.request_info)

    def acknowledge(self):
        self.start_send(self.ack_info)


