import json
import os
import queue
import socket
import time
from urllib.parse import urlparse
import threading
import logging
from traitlets import HasTraits, Dict, Unicode, List, Float, default,Any, Bool

# socket_path = "/sockets/app.sock"
APP_HOST = os.getenv("APP_HOST", "unix:///sockets/app.sock")
LOG_PATH = os.getenv("LOG_PATH", "/var/log/cuterbot/display.log")

REQUEST = "request"
SESSION_REQ = 11
DATA_BACK_REQ = 12
DATA_SAVE_REQ = 13
DATA_WHOLE_REQ = 14

ACKNOWLEDGE = "acknowledge"
SESSION_ACK = 21
DATA_BACK_ACK = 22
DATA_SAVE_ACK = 23
DATA_WHOLE_ACK = 24

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                     handlers = [
                         logging.FileHandler(LOG_PATH, encoding="utf-8"),
                         logging.StreamHandler(),
                     ],)

class UnixSocketSession(HasTraits):
    # flag_receive_instant = Bool(default_value=False).tag(config=True)
    instant_info = Any()
    """
    instant_info = Dict(
        key_trait=Unicode(), value_trait=Dict(
            key_trait=Unicode(),
            value_trait=List(Float()),
        ),).tag(config=True)

    @default("instant_info")
    def _default_instant_info(self):
        # Runs fresh for every new PowerMonitor() instance
        return {
            "System": {"start_time": [], "end_time": [], "avg_power":[], "max_power":[], "max_current":[], "min_voltage":[]},
            "CPU": {"start_time": [], "end_time": [], "avg_power":[], "max_power":[], "max_current":[], "min_voltage":[]},
            "GPU": {"start_time": [], "end_time": [], "avg_power":[], "max_power":[], "max_current":[], "min_voltage":[]},
        }
    """

    def __init__(self, role: str = "Server", max_queue_size: int = 1000, *args, **kwargs):
        super().__init__(*args, **kwargs)


        self.role = role
        self.sock = None
        self.session_recv = None
        self.session_send = None
        self.parsed = urlparse(APP_HOST)
        self.scheme = self.parsed.scheme
        self.socket_path = self.parsed.path     # Extracts "/sockets/app.sock"
        self.hostname = self.parsed.hostname
        self.port = self.parsed.port
        self.max_queue_size= max_queue_size
        self.in_data_queue = queue.Queue()
        self.spill_path = None
        self.recv_message = []
        self.request_info = None
        self.ack_info = None
        self.acknowledge = None
        self.send_lock = threading.Lock()  # Rule 1: Protects sendall()
        self._closed_send = False
        self._closed_recv = None
        self.out_data = None
        self.recv_handle_threading = None
        self.server_setup_threading = None
        self.receive_instant = True
        self.instant_info = None


    def session_init(self):
        if self.role == "Server":
            self._closed = False
            self.server_setup_threading = threading.Thread(target=self.setup_server_session_recv, daemon=True)
            self.server_setup_threading.start()

            self.setup_server_session_send()

        elif self.role == "Client":
            self.server_setup_threading = threading.Thread(target=self.setup_client_session_recv, daemon=True)
            self.server_setup_threading.start()

            self.setup_client_session_send()


    # Server Session setup
    def setup_server_session_recv(self):
        if self.scheme == "unix":
            # Atomically remove stale socket without a race condition
            try:
                os.remove(self.socket_path)
            except FileNotFoundError:
                pass

            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            # setup session for server
            self.sock.bind(self.socket_path)
            os.chmod(self.socket_path, 0o666)
            # print(f"[Server Session SetUp] Server is Listening on {self.socket_path}...")
            logger.info(f"[Session SetUp for {self.role}] Server is Listening on {self.socket_path}...")
            self.sock.listen(5)
            # Freezes ONLY this background thread until a sender connects; server.accept() is a blocking call by default,
            # execution pauses on that line until an incoming connection arrives.
            _conn, _ = self.sock.accept() # wait and accept() always returns a 2-item tuple: (client_socket, client_address)
            self.session_recv = _conn
            # print(f"[Server Session SetUp] Server Session is setup on socket --> {self.socket_path}")
            logger.info(f"[Session SetUp for {self.role}] Session for Sever Receiving is setup on socket --> {self.socket_path}")
        else:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            # setup server session
            self.sock.bind((self.hostname, self.port))
            self.sock.listen(5)
            _conn, _ = self.sock.accept()
            self.session_recv = _conn

        self.spill_path = os.path.join("/", self.socket_path.split("/")[0], "server_overflow.jsonl")
        self.recv_handle_threading = threading.Thread(target=self.handle_receiving, daemon=True)
        self.recv_handle_threading.start()


    def setup_server_session_send(self):
        # 1. Wait for the server's .sock file is released for session connection
        while not os.path.exists(self.socket_path):
            time.sleep(0.5)

        if self.scheme == "unix":
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            # setup client session
            self.sock.connect(self.socket_path)
            self.session_send = self.sock
            # print(f"[Client Session SetUp] Client session is setup on socket --> {self.socket_path}")
            logger.info(f"[Session SetUp for {self.role}] Session for Server Sending is setup on socket --> {self.socket_path}")
        else:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            # setup client session
            self.sock.connect((self.hostname, self.port))
            self.session_send = self.sock


    # Client Session setup
    def setup_client_session_recv(self):
        if self.scheme == "unix":
            # Atomically remove stale socket without a race condition
            try:
                os.remove(self.socket_path)
            except FileNotFoundError:
                pass

            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            # setup session for server
            self.sock.bind(self.socket_path)
            os.chmod(self.socket_path, 0o666)
            # print(f"[Server Session SetUp] Server is Listening on {self.socket_path}...")
            logger.info(f"[Session SetUp for {self.role}] Client is Listening on {self.socket_path}...")
            self.sock.listen(5)
            # Freezes ONLY this background thread until a sender connects; server.accept() is a blocking call by default,
            # execution pauses on that line until an incoming connection arrives.
            _conn, _ = self.sock.accept() # wait and accept() always returns a 2-item tuple: (client_socket, client_address)
            self.session_recv = _conn
            # print(f"[Server Session SetUp] Server Session is setup on socket --> {self.socket_path}")
            logger.info(f"[Session SetUp for {self.role}] Session for Client Receiving is setup on socket --> {self.socket_path}")
        else:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            # setup server session
            self.sock.bind((self.hostname, self.port))
            self.sock.listen(5)
            _conn, _ = self.sock.accept()
            self.session_recv = _conn

        self.spill_path = os.path.join("/", self.socket_path.split("/")[0], "client_overflow.jsonl")
        self.recv_handle_threading = threading.Thread(target=self.handle_receiving, daemon=True)
        self.recv_handle_threading.start()


    def setup_client_session_send(self):
        # 1. Wait for the server's .sock file is released for session connection
        while not os.path.exists(self.socket_path):
            time.sleep(0.5)

        if self.scheme == "unix":
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            # setup client session
            self.sock.connect(self.socket_path)
            self.session_send = self.sock
            # print(f"[Client Session SetUp] Client session is setup on socket --> {self.socket_path}")
            logger.info(f"[Session SetUp for {self.role}] Session for Client Sending is setup on socket --> {self.socket_path}")
        else:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            # setup client session
            self.sock.connect((self.hostname, self.port))
            self.session_send = self.sock

        self._closed = False
        self.spill_path = os.path.join("/", self.socket_path.split("/")[0], "client_overflow.jsonl")
        self.recv_handle_threading = threading.Thread(target=self.handle_receiving, daemon=True)
        self.recv_handle_threading.start()


    def _spill_oldest_to_disk(self, batch_size_dump: int = 100):
        """Drains a batch of oldest messages to disk without dropping any data."""
        spilled = []
        for _ in range(batch_size_dump):
            try:
                spilled.append(self.in_data_queue.get_nowait())
            except queue.Empty:
                break

        if spilled:
            # Append as JSON Lines (1 JSON object per line) for fast streaming writes
            with open(self.spill_path, "a", encoding="utf-8") as f:
                for item in spilled:
                    f.write(json.dumps(item) + "\n")
            logger.warning(
                f"[Receiving Handler for {self.role}] Queue full: dumped"
                f" {len(spilled)} items to {self.spill_path}"
            )

    def handle_receiving(self):
        logger.info(f"[Receiving Handler for {self.role}] Receiving Handler is starting...")
        try:
            while not self._closed_recv:  # ✅ Stays in the exact same stack frame forever
                if self.in_data_queue.full():
                    # self.get_message()
                    # If queue is full, dump oldest 100 items to disk instead of dropping them
                    self._spill_oldest_to_disk(batch_size_dump=100)

                with self.session_recv.makefile("r", encoding="utf-8") as f:
                    logger.info(f"[Receiving Handler for {self.role}] Start Loading Received Data!")
                    for line in f:
                        if self._closed_recv:
                            logger.info(f"[Receiving Handler for {self.role}] Receiving Handler is closed before reading!")
                            break
                        if line.strip():
                            _info = json.loads(line)
                            self.instant_info = _info
                            logger.info(f"[Receiving Handler for {self.role}] Data Received: {self.instant_info}")
                            # self.flag_receive_instant = not self.flag_receive_instant
                            self.in_data_queue.put(_info, timeout=0.5)

                time.sleep(0.5)

            logger.info(f"[Receiving Handler for {self.role}] Receiving Handler is closed!")

        except (OSError, json.JSONDecodeError) as e:
            logger.error(f"[Send Handler for {self.role}] Receiving data failed: {e}")
            pass

        # If the connection dropped and you want auto-reconnect, wait briefly and loop again

    def get_message(self):
        """Non-blocking helper for any thread to read received dicts."""
        if os.path.isfile(self.spill_path):
            for line in open(self.spill_path):
                self.recv_message.append(json.loads(line))
        try:
            self.recv_message.append(self.in_data_queue.get_nowait())
            logger.info(f"[Receiving Handler for {self.role}] New info is received for next Processing: {self.recv_message}")
            # print(f"[Receiving Handler for {self.role}] New info is received for next Processing:", self.recv_info)
            return self.recv_message

        except queue.Empty:
            return None


    def handle_sending(self):
        if self._closed_send:
            return False

        try:
            # print(f"[Send Handler for {self.role}] The data to be sent {self.out_data}")
            logger.error(f"[Send Handler for {self.role}] The data to be sent : {self.out_data}")
            # for list of float data, e.g.  floats = [3.14, 2.718, 1.618, 99.95]
            payload = (json.dumps(self.out_data) + "\n").encode("utf-8")
            with self.send_lock:
                self.session_send.sendall(payload)

        except (OSError, json.JSONDecodeError) as e:
            logger.error(f"[Send Handler for {self.role}] Sending data failed: {e}")
            self.close_session_send()
            return False


    def request(self):
        self.out_data = self.request_info
        self.handle_sending()


    def acknowledge(self):
        self.out_data = self.ack_info
        self.handle_sending()


    def close_session_send(self, wait: bool = True):
        """Unblocks the reader thread and optionally waits for it to finish."""
        if not self._closed_send:
            self._closed_send = True

            try:
                # shutdown() immediately wakes up blocked recv() across threads on Linux
                self.session_send.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

            try:
                self.session_send.close()
            except OSError:
                pass


    def close_session_recv(self, wait: bool = True):
        """Unblocks the reader thread and optionally waits for it to finish."""
        if not self._closed_recv:
            self._closed_recv = True

            try:
                # shutdown() immediately wakes up blocked recv() across threads on Linux
                self.session_recv.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

            try:
                self.session_recv.close()
            except OSError:
                pass

    """
    def handle_receiving(self):
        # Reads one complete JSON message from a connected client.
        try:
            with self.master.makefile("r", encoding="utf-8") as f:
                for line in f:
                    _info = json.loads(line)
                    self.in_data_queue.put(_info)

                logger.info(f"[Receiving Handler for {self.role}] Raw Data is received : {self.recv_info}")
                print(f"[Receiving Handler for {self.role}] Raw Data is received: {self.recv_info}")

        except (OSError, json.JSONDecodeError) as e:
            # Safely ignore abrupt disconnects when sender closes the socket
            logger.error(f"[Receiving Handler for {self.role}] Receieving data failed: {e}")
            pass

        finally:
            self.close()
    """



    """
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
    """
    """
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


    def recv_worker(self):
        # socket_path = "/sockets/app.sock"
        """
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
    """
        # self.server.listen(5)
        # print(f"[Main Receiver Thread] Receiver is Listening on {self.socket_path}...")
        # logger.info(f"[Main Receiver Thread] Receiver is Listening on {self.socket_path}...")

        while True:
            # Freezes ONLY this background thread until a sender connects; server.accept() is a blocking call by default,
            # execution pauses on that line until an incoming connection arrives.
            # _conn, _ = self.server.accept() # wait and accept() always returns a 2-item tuple: (client_socket, client_address)
            # Spawn a quick handler thread so multiple senders don't block each other either
            self.recv_handle_threading = threading.Thread(target=self.handle_client_recv, args=(_conn,), daemon=True)
            self.recv_handle_threading.start()
            self.recv_handle_threading.join()
    """


    """
    def setup_send(self):
        if self.scheme == "unix":
            while not os.path.exists(self.socket_path):
                logger.error(f"[Main Send Thread] Unix Socket does not exits, Recheck in 0.5 seconds...")
                print(f"[Main Send Thread] Unix Socket does not exits, Recheck in 0.5 seconds...")
                time.sleep(0.5)
        n = 0
        while True:
            if n >= 100:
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
                
                if self.scheme == "unix":
                    _client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    _client.connect(self.socket_path)  # Connects to "/sockets/app.sock"
                    logger.error(f"[Main Send Thread] Connect to {self.socket_path}")
                    print(f"[Main Send Thread] Connect to {self.socket_path}")

                else:
                    _client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    _client.connect((self.hostname, self.port))
                    logger.info(f"[Main Send Thread] Connected to {self.hostname}:{self.port}")
                 
                self.send_handle_threading = threading.Thread(target=self.handle_client_send, args=(out_data,), daemon=True)
                self.send_handle_threading.start()
                # 3. Wait here until the sender thread exits (e.g., on disconnect)
                self.send_handle_threading.join()

           # except (socket.error, FileNotFoundError, ConnectionRefusedError) as e:
           #     logger.error(f"[Main Send Thread] Connection failed: {e}. Retrying in 2 seconds...")
           #     print(f"[Main Send Thread] Connection failed: {e}. Retrying in 0.2 seconds...")

            finally:
                time.sleep(2)
                
                if _client:
                    try:
                        _client.close()
                    except OSError:
                        pass
                
    """


    """
    def request(self):
        self.start_send(self.request_info)


    def acknowledge(self):
        self.start_send(self.ack_info)
    """


