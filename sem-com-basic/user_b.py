import socket
import pickle
from shared_model import encode, decode

HOST = 'localhost'
PORT = 12345

s = socket.socket()
s.bind((HOST, PORT))
s.listen(1)
conn, addr = s.accept()

print("User A connected...\n")

while True:
    # Receive semantic vector from A
    data = conn.recv(4096)
    received_vector = pickle.loads(data)

    print("\n--- Received by B ---")
    print("Semantic vector:", received_vector[:5], "...")  # short preview
    print("Decoded message:", decode(received_vector))
    print("---------------------")

    user_input = input("You (B): ")
    semantic_vector = encode(user_input)

    # Send semantic vector back to A
    conn.send(pickle.dumps(semantic_vector))
