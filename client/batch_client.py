# batch_client.py
import os
import select
import socket
import struct
import time

HOST = "127.0.0.1"
PORT = 12345

os.makedirs("results", exist_ok=True)

COMMANDS = [
    ("load:data/data.csv", "load"),
    # baseline plots
    ("plot:line:rooms:price", "line_rooms_price"),
    ("plot:scatter:area:price", "scatter_area_price"),
    ("plot:bar:rooms:price", "bar_rooms_price"),
    ("plot:hist:price", "hist_price"),
    ("plot:box:price", "box_price"),
    ("plot:violin:rooms:price", "violin_rooms_price"),
    ("plot:heatmap:corr", "heatmap_corr"),
    ("plot:strip:rooms:price", "strip_rooms_price"),
    ("plot:swarm:rooms:price", "swarm_rooms_price"),
    ("plot:dist:price", "dist_price"),
    # baseline stats
    ("stat:mean:price", "mean_price"),
    ("stat:median:price", "median_price"),
    ("stat:std:price", "std_price"),
    ("stat:var:price", "var_price"),
    ("stat:min:price", "min_price"),
    ("stat:max:price", "max_price"),
    ("stat:corr:area:price", "corr_area_price"),
    ("stat:cov:rooms:price", "cov_rooms_price"),
    ("stat:value_counts:rooms", "value_counts_rooms"),
    # ML commands (train => text + image, predict => text + image, score => text + image, kmeans => text + image)
    ("ml:train_linear_regression:price:area,rooms", "ml_train_lr"),
    ("ml:predict:linreg_price_area_rooms:2000,3", "ml_predict_2000_3"),
    ("ml:score:linreg_price_area_rooms:r2", "ml_score_r2"),
    ("ml:kmeans:3:area,price", "ml_kmeans_area_price"),
]


def send_command(sock, cmd):
    data = cmd.encode("utf-8")
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        part = sock.recv(n - len(buf))
        if not part:
            raise Exception("Connection closed")
        buf += part
    return buf


def read_one_frame(sock):
    """Read one framed response. Returns (type_byte, payload_bytes) or (None, None) if closed."""
    rtype = sock.recv(1)
    if not rtype:
        return None, None
    length_bytes = recv_exact(sock, 4)
    length = struct.unpack(">I", length_bytes)[0]
    payload = recv_exact(sock, length)
    return rtype, payload


def read_response_all(sock, save_name, stats_file):
    """
    Read first frame (blocking) then attempt to read subsequent frames
    while socket shows readable (non-blocking check via select with zero timeout).
    Save text into stats_file and images into results/<save_name>_#.jpg
    """
    # blocking first frame
    rtype, payload = read_one_frame(sock)
    if rtype is None:
        return

    imgs_saved = 0
    if rtype == b"T":
        text = payload.decode("utf-8")
        print("[TEXT]", text)
        with open(stats_file, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    elif rtype == b"I":
        imgs_saved += 1
        img_path = f"results/{save_name}_{imgs_saved}.jpg"
        with open(img_path, "wb") as f:
            f.write(payload)
        print("[IMAGE SAVED]", img_path)
    else:
        print("Unknown response type", rtype)
        return

    # now read more frames while socket is readable immediately
    while True:
        rlist, _, _ = select.select([sock], [], [], 0)
        if not rlist:
            break
        # there's data; read another frame
        rtype2, payload2 = read_one_frame(sock)
        if rtype2 is None:
            break
        if rtype2 == b"T":
            text = payload2.decode("utf-8")
            print("[TEXT]", text)
            with open(stats_file, "a", encoding="utf-8") as f:
                f.write(text + "\n")
        elif rtype2 == b"I":
            imgs_saved += 1
            img_path = f"results/{save_name}_{imgs_saved}.jpg"
            with open(img_path, "wb") as f:
                f.write(payload2)
            print("[IMAGE SAVED]", img_path)
        else:
            print("Unknown frame type:", rtype2)
            break


def main():
    stats_file = "results/stats.txt"
    if os.path.exists(stats_file):
        os.remove(stats_file)

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((HOST, PORT))

    for cmd, name in COMMANDS:
        print("->", cmd)
        send_command(s, cmd)
        read_response_all(s, name, stats_file)
        # small pause to avoid overwhelming server
        time.sleep(0.08)

    # exit
    send_command(s, "exit")
    read_response_all(s, "exit_response", stats_file)

    s.close()


if __name__ == "__main__":
    main()
