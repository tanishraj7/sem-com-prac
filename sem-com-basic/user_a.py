import socket
import pickle
from shared_model import encode, decode

HOST = 'localhost'
PORT = 12345

s = socket.socket()
s.connect((HOST, PORT))

print("Connected to User B\n")

while True:
    user_input = input("You (A): ")
    semantic_vector = encode(user_input)

    # Send semantic vector
    s.send(pickle.dumps(semantic_vector))

    # Receive semantic vector response from B
    response_vector = pickle.loads(s.recv(4096))

    print("\n--- Received by A ---")
    print("Semantic vector:", response_vector[:5], "...")  # short preview
    print("Decoded message:", decode(response_vector))
    print("---------------------\n")
