import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;

public class HdfsDeleteDirectory {

    public static boolean deleteHdfsDirectory(String hdfsPath) {
        Configuration conf = new Configuration();
        try (FileSystem fs = FileSystem.get(conf)) {
            Path path = new Path(hdfsPath);
            boolean deleted = fs.delete(path, true);  // true = recursive
            if (deleted) {
                System.out.println("Successfully deleted: " + hdfsPath);
            } else {
                System.out.println("Failed to delete: " + hdfsPath);
            }
            return deleted;
        } catch (Exception e) {
            System.err.println("Error deleting " + hdfsPath + ": " + e.getMessage());
            return false;
        }
    }

    public static void main(String[] args) {
        if (args.length > 0) {
            deleteHdfsDirectory(args[0]);
        } else {
            deleteHdfsDirectory("/path/to/your/directory");
        }
    }
}
