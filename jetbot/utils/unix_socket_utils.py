import json
import os
import queue
import socket
import time
from urllib.parse import urlparse
import threading

# Thread-safe queue to pass received data from the socket thread to your main script
data_queue = queue.Queue()

def unix_socket_recv():
    # socket_path = "/sockets/app.sock"
    app_host = os.getenv("APP_HOST", "unix:///sockets/app.sock")
    parsed = urlparse(app_host)

    # 1. Start the socket server in a background daemon thread
    listener_thread = threading.Thread(
        target=recv_server_worker, args=(parsed, ), daemon=True
    )
    listener_thread.start()

    # 2. Your main script continues running immediately without halting!
    print("[Main Thread] Doing other work right away...")
    while True:
        # Check if new float data arrived from the background thread (non-blocking)
        try:
            latest_floats = data_queue.get_nowait()
            print("[Main Thread] Processing new floats:", latest_floats)
            return latest_floats

        except queue.Empty:
            pass

        # Simulate your main script doing other tasks
        print("[Main Thread] Running main task...")
        time.sleep(1)



def handle_client_recv(conn):
  """Reads one complete JSON message from a connected client."""
  try:
    with conn.makefile("r", encoding="utf-8") as f:
      for line in f:
        numbers = json.loads(line)
        data_queue.put(numbers)
  finally:
    conn.close()

def recv_server_worker(parsed):
    # socket_path = "/sockets/app.sock"
    scheme = parsed.scheme
    socket_path = parsed.path  # Extracts "/sockets/app.sock"

    if scheme == "unix":
        if os.path.exists(socket_path):
            os.remove(socket_path)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(socket_path)
        os.chmod(socket_path, 0o666)
        print("Listening on", socket_path)
    else:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind((parsed.hostname, parsed.port))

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
    print(f"[Background Thread] Listening on {socket_path}...")
    # raw_data = []
    while True:
      # Freezes ONLY this background thread until a sender connects
      conn, _ = server.accept() # wait and accept() always returns a 2-item tuple: (client_socket, client_address)
      # Spawn a quick handler thread so multiple senders don't block each other either
      threading.Thread(target=handle_client_recv, args=(conn,), daemon=True).start()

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

def unix_socket_send(out_data):
    #socket_path = "/sockets/app.sock"
    app_host = os.getenv("APP_HOST", "unix:///sockets/app.sock")
    parsed = urlparse(app_host)

    listener_thread = threading.Thread(
        target=send_server_worker, args=(parsed, out_data), daemon=True
    )
    listener_thread.start()

def handle_client_send(client, out_data):
    # for list of float data, e.g.  floats = [3.14, 2.718, 1.618, 99.95]
    payload = (json.dumps(out_data) + "\n").encode("utf-8")
    client.sendall(payload)
    client.close()

def send_server_worker(parsed, out_data):
    # Wait for the socket file to be created by the receiver container
    socket_path = parsed.path   # Extracts "/sockets/app.sock"
    scheme = parsed.scheme
    if scheme == "unix":
        while not os.path.exists(socket_path):
            time.sleep(0.5)

    while True:
        if parsed.scheme == "unix":
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.connect(socket_path)  # Connects to "/sockets/app.sock"
        else:
            client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            client.connect((parsed.hostname, parsed.port))

        threading.Thread(target=handle_client_send, args=(client, out_data, ), daemon=True).start()
        """
        # Wait briefly for the receiver container to create the socket file
        while not os.path.exists(socket_path):
            time.sleep(0.5)
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.connect(socket_path)
        """


def recv_power_stats(time_period):
    start_time = time_period[0]
    end_time = time_period[1]
