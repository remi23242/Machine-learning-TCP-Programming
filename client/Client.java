import java.io.*;
import java.net.*;
import java.nio.ByteBuffer;

public class Client {
    private Socket sock;
    private DataOutputStream out;
    private InputStream in;

    public Client(String host, int port) throws Exception {
        sock = new Socket(host, port);
        out = new DataOutputStream(sock.getOutputStream());
        in = sock.getInputStream();
        sock.setSoTimeout(300);   // <-- Prevents hanging forever
    }

    // Send command with length prefix
    public void sendCommand(String cmd) throws Exception {
        byte[] bytes = cmd.getBytes("UTF-8");
        out.write(ByteBuffer.allocate(4).putInt(bytes.length).array());
        out.write(bytes);
        out.flush();
    }

    // Read all frames for a single command
    public void readResponse(String savePrefix) throws Exception {
        int fileCounter = 1;

        try {
            while (true) {

                int t = in.read();
                if (t == -1) return;

                byte type = (byte) t;

                byte[] lenb = new byte[4];
                readFully(in, lenb, 0, 4);
                int length = ByteBuffer.wrap(lenb).getInt();

                byte[] payload = new byte[length];
                readFully(in, payload, 0, length);

                // Handle this frame
                if (type == 'T') {
                    System.out.println("[TEXT] " + new String(payload, "UTF-8"));
                } else if (type == 'I') {
                    String fname = sanitize(savePrefix) + "_" + fileCounter + ".jpg";
                    FileOutputStream fos = new FileOutputStream(fname);
                    fos.write(payload);
                    fos.close();
                    System.out.println("[IMAGE SAVED] " + fname);
                    fileCounter++;   // IMPORTANT: correctly increments counter
                }

                // Try to see if more frames exist (non-blocking)
                if (in.available() == 0) break;
            }
        }
        catch (SocketTimeoutException ste) {
            // No more frames → return
        }
    }

    private static void readFully(InputStream in, byte[] buf, int off, int len) throws IOException {
        int read = 0;
        while (read < len) {
            int r = in.read(buf, off + read, len - read);
            if (r == -1) throw new EOFException();
            read += r;
        }
    }

    private static String sanitize(String s) {
        return s.replaceAll("[^a-zA-Z0-9\\-_\\.]", "_");
    }

    public void close() throws Exception {
        sock.close();
    }

    public static void main(String[] args) throws Exception {
        Client c = new Client("127.0.0.1", 12345);
        BufferedReader br = new BufferedReader(new InputStreamReader(System.in));

        System.out.println("Connected. Type commands like:");
        System.out.println("  load:data/data.csv");
        System.out.println("  stat:mean:price");
        System.out.println("  plot:heatmap:corr");
        System.out.println("  ml:train_linear_regression:price:area,rooms");
        System.out.println("  ml:predict:<model_name>:2000,3");
        System.out.println("  ml:score:<model_name>:r2");
        System.out.println("  ml:kmeans:3:area,price");
        System.out.println("-------------------------------------");

        while (true) {
            System.out.print("-> ");
            String cmd = br.readLine();
            if (cmd == null) break;

            c.sendCommand(cmd);
            c.readResponse(cmd);

            if (cmd.equals("exit")) break;
        }

        c.close();
    }
}
