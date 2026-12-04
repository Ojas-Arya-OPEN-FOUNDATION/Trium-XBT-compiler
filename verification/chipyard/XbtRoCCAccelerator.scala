package freechips.rocketchip.subsystem

import chisel3._
import chisel3.util._
import org.chipsalliance.cde.config._
import freechips.rocketchip.tile._
import freechips.rocketchip.diplomacy._
import freechips.rocketchip.rocket._

/** RV64 RoCC transport. See TRACK2_INTEGRATION.md for the command ABI.
  * The SV adapter owns buffering and register state; no duplicate Scala ALU.
  */
class XbtRoCCAccelerator(opcodes: OpcodeSet)(implicit p: Parameters) extends LazyRoCC(opcodes) {
  override lazy val module = new XbtRoCCAcceleratorModuleImp(this)
}

class XbtRoCCAcceleratorModuleImp(outer: XbtRoCCAccelerator)(implicit p: Parameters)
    extends LazyRoCCModuleImp(outer) {
  require(xLen == 64, "XBT transport requires RV64 scalar operands")
  val adapter = Module(new XbtRoCCAdapterBlackBox)
  val a = adapter.io
  a.clk := clock
  a.rst_n := ~reset.asBool
  a.rocc_cmd_valid := io.cmd.valid
  io.cmd.ready := a.rocc_cmd_ready
  a.rocc_cmd_inst_opcode := io.cmd.bits.inst.opcode
  a.rocc_cmd_inst_rd := io.cmd.bits.inst.rd
  a.rocc_cmd_inst_rs1 := io.cmd.bits.inst.rs1
  a.rocc_cmd_inst_rs2 := io.cmd.bits.inst.rs2
  a.rocc_cmd_inst_funct3 := Cat(io.cmd.bits.inst.xd, io.cmd.bits.inst.xs1, io.cmd.bits.inst.xs2)
  a.rocc_cmd_inst_funct7 := io.cmd.bits.inst.funct
  a.rocc_cmd_inst_xd := io.cmd.bits.inst.xd
  a.rocc_cmd_inst_xs1 := io.cmd.bits.inst.xs1
  a.rocc_cmd_inst_xs2 := io.cmd.bits.inst.xs2
  a.rocc_cmd_rs1_data := io.cmd.bits.rs1
  a.rocc_cmd_rs2_data := io.cmd.bits.rs2
  io.resp.valid := a.rocc_resp_valid
  a.rocc_resp_ready := io.resp.ready
  io.resp.bits.rd := a.rocc_resp_rd
  io.resp.bits.data := a.rocc_resp_data
  io.busy := a.rocc_busy
  io.interrupt := a.rocc_interrupt
  io.mem.req.valid := false.B
  io.mem.req.bits := DontCare
}

class XbtRoCCAdapterBlackBox extends BlackBox(Map("ROCC_TRANSPORT" -> 1, "USE_BRENT_KUNG" -> 1))
    with HasBlackBoxResource {
  override def desiredName = "riscv_xbt_rocc_adapter"
  val io = IO(new Bundle {
    val clk = Input(Clock())
    val rst_n = Input(Bool())
    val rocc_cmd_valid = Input(Bool())
    val rocc_cmd_ready = Output(Bool())
    val rocc_cmd_inst_opcode = Input(UInt(7.W))
    val rocc_cmd_inst_rd = Input(UInt(5.W))
    val rocc_cmd_inst_rs1 = Input(UInt(5.W))
    val rocc_cmd_inst_rs2 = Input(UInt(5.W))
    val rocc_cmd_inst_funct3 = Input(UInt(3.W))
    val rocc_cmd_inst_funct7 = Input(UInt(7.W))
    val rocc_cmd_inst_xd = Input(Bool())
    val rocc_cmd_inst_xs1 = Input(Bool())
    val rocc_cmd_inst_xs2 = Input(Bool())
    val rocc_cmd_rs1_data = Input(UInt(64.W))
    val rocc_cmd_rs2_data = Input(UInt(64.W))
    val rocc_resp_valid = Output(Bool())
    val rocc_resp_ready = Input(Bool())
    val rocc_resp_rd = Output(UInt(5.W))
    val rocc_resp_data = Output(UInt(64.W))
    val rocc_busy = Output(Bool())
    val rocc_interrupt = Output(Bool())
  })
  addResource("/hw/riscv_xbt_extension.sv")
  addResource("/hw/riscv_xbt_rocc_adapter.sv")
}

class WithXbtRoCCAccelerator extends Config((site, here, up) => {
  case BuildRoCC => up(BuildRoCC) ++ Seq((p: Parameters) =>
    LazyModule(new XbtRoCCAccelerator(OpcodeSet.custom0)(p)))
})
