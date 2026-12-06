using System; using System.Collections.Concurrent; using System.Collections.Generic; using System.Diagnostics;
using System.Globalization; using System.IO; using System.Linq; using System.Threading; using System.Threading.Tasks;
using OcrScanner.NeuralNet;
// Trains the line model on .NET 8 (with SIMD, much faster than .NET Framework or Mono) with samples
// streamed by OcrScanner.Trainer --emit processes. See README "Training the line model".
// Usage: dotnet LineTrainer8.dll TEST.bin OUT.bin STEPS BATCH THREADS LR [INIT.bin]
// Environment: GEN_CMD (e.g. mono), GEN_ARGS (OcrScanner.Trainer.exe --emit ...), GEN_PROCS.
static class Train8 {
  const string Labels = " !\"#%&'()*+,-./0123456789:;=?@ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz£";
  static LineSample Read(BinaryReader br){ int w=br.ReadInt32(); int n=br.ReadInt32(); var t=new int[n]; for(int i=0;i<n;i++) t[i]=br.ReadInt32();
    var b=br.ReadBytes(32*w); if(b.Length<32*w) throw new EndOfStreamException(); var px=new float[32*w]; for(int i=0;i<px.Length;i++) px[i]=b[i]/255f;
    return new LineSample{Image=px,Width=w,Target=t,Text=new string(t.Select(k=>Labels[k-1]).ToArray())}; }
  static int Lev(string a,string b){var p=new int[b.Length+1];var c=new int[b.Length+1];for(int j=0;j<=b.Length;j++)p[j]=j;for(int i=1;i<=a.Length;i++){c[0]=i;for(int j=1;j<=b.Length;j++)c[j]=Math.Min(Math.Min(p[j]+1,c[j-1]+1),p[j-1]+(a[i-1]==b[j-1]?0:1));var x=p;p=c;c=x;}return p[b.Length];}
  static double Cer(LineNet net,List<LineSample> set,out string ex){ long e=0,n=0; string first=null; object g=new object();
    Parallel.ForEach(Partitioner.Create(0,set.Count,16),new ParallelOptions{MaxDegreeOfParallelism=4},r=>{var ws=net.CreateWorkspace(); long le=0,ln=0; for(int i=r.Item1;i<r.Item2;i++){var s=set[i]; net.Forward(s.Image,s.Width,ws); var got=net.Decode(ws).Text; le+=Lev(got,s.Text); ln+=s.Text.Length; if(i<40&&got!=s.Text) lock(g) if(first==null) first="\""+s.Text+"\" -> \""+got+"\"";} lock(g){e+=le;n+=ln;}});
    ex=first; return n==0?double.NaN:(double)e/n; }
  static void Log(string m){ Console.WriteLine("["+DateTime.Now.ToString("HH:mm:ss")+"] "+m); }
  public static void Main(string[] args){
    string testFile=args[0], output=args[1]; int steps=int.Parse(args[2]); int batch=int.Parse(args[3]); int threads=int.Parse(args[4]); float lr=float.Parse(args[5],CultureInfo.InvariantCulture);
    string init=args.Length>6?args[6]:null; string spec="c16 p2x2 c32 p2x2 c64 p2x1 c96 p2x1 t192 t192d2 t192d4";
    var tests=new List<KeyValuePair<string,List<LineSample>>>();
    using(var br=new BinaryReader(File.OpenRead(testFile))) while(br.BaseStream.Position<br.BaseStream.Length){ string name=br.ReadString(); int n=br.ReadInt32(); var l=new List<LineSample>(); for(int i=0;i<n;i++){ br.ReadString(); l.Add(Read(br)); } tests.Add(new KeyValuePair<string,List<LineSample>>(name,l)); }
    Log("tests: "+string.Join(", ",tests.Select(t=>t.Key+" "+t.Value.Count)));
    var net=init!=null?LineNet.Load(init):new LineNet(spec,Labels); Log("params "+net.Parameters.Length);
    var queue=new BlockingCollection<LineSample>(4000);
    // Start generator processes (GEN_CMD, GEN_ARGS, GEN_PROCS); each streams samples on its stdout.
    int procs=int.Parse(Environment.GetEnvironmentVariable("GEN_PROCS")??"2");
    for(int p=0;p<procs;p++){
      var psi=new ProcessStartInfo(Environment.GetEnvironmentVariable("GEN_CMD"),Environment.GetEnvironmentVariable("GEN_ARGS")){RedirectStandardOutput=true,RedirectStandardError=true,UseShellExecute=false};
      var proc=Process.Start(psi); int pid=p;
      proc.ErrorDataReceived+=(o,e)=>{ if(e.Data!=null&&e.Data.Length>0&&e.Data[0]=='[') Log("gen"+pid+": "+e.Data); }; proc.BeginErrorReadLine();
      new Thread(()=>{ var br=new BinaryReader(new BufferedStream(proc.StandardOutput.BaseStream,1<<20)); try{ while(true) queue.Add(Read(br)); }catch(Exception ex){ Log("generator "+pid+" ended: "+ex.GetType().Name); } }){IsBackground=true}.Start();
      AppDomain.CurrentDomain.ProcessExit+=(o,e)=>{ try{ proc.Kill(); }catch{} };
    }
    var pool=new List<LineSample>(); var rnd=new Random(3); int poolMax=6000;
    var trainer=new LineNetTrainer(net,threads){LearningRate=lr, Dropout=0.2f};
    var sw=Stopwatch.StartNew(); double lossAvg=0, best=double.MaxValue; long seen=0; int evalEvery=1000;
    for(int step=1;step<=steps;step++){
      // take fresh samples into the shuffle pool
      int want=batch; while(want>0){ LineSample s; if(!queue.TryTake(out s, pool.Count<batch*4?-1:0)) break; seen++; if(pool.Count<poolMax) pool.Add(s); else pool[rnd.Next(pool.Count)]=s; want--; }
      var chosen=new LineSample[batch]; for(int i=0;i<batch;i++) chosen[i]=pool[rnd.Next(pool.Count)];
      double prog=(double)step/steps; trainer.LearningRate=(float)(lr*Math.Min(1.0,step/500.0)*(0.03+0.97*0.5*(1+Math.Cos(Math.PI*prog))));
      trainer.TrainBatch(batch,(i,r)=>chosen[i]);
      lossAvg=step==1?trainer.LastLoss:lossAvg*0.98+trainer.LastLoss*0.02;
      if(step%100==0) Log(string.Format(CultureInfo.InvariantCulture,"step {0} loss {1:F3} lr {2:G3} {3:F1} lines/s, {4} new samples, skipped {5}",step,lossAvg,trainer.LearningRate,step*batch/sw.Elapsed.TotalSeconds,seen,trainer.LastSkipped));
      if(step%evalEvery==0||step==steps){ double score=0; var parts=new List<string>(); string ex0=null;
        foreach(var t in tests){ string ex; double c=Cer(net,t.Value,out ex); parts.Add(t.Key+" "+(c*100).ToString("F1",CultureInfo.InvariantCulture)+"%"); score+=(t.Key=="real"?2:1)*c; if(t.Key=="real") ex0=ex; }
        Log("EVAL step "+step+": CER "+string.Join(", ",parts)+(ex0!=null?"   e.g. "+ex0:""));
        if(score<=best){ best=score; net.Save(output); Log("  saved "+output); } net.Save(output+".last"); }
    }
  }
}
