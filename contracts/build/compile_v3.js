// Compiles all contracts (same settings as compile_artifact.js) and adds GovernanceEngineV3.
// Usage (from the repository root): node contracts/build/compile_v3.js [SRC_DIR] [OUT_JSON] [--force]
// Defaults: SRC_DIR contracts, OUT_JSON scripts/contracts_artifact_v3.json. The sources are in contracts/src,
// so pass SRC_DIR. Refuses to overwrite an existing OUT_JSON unless --force is given; use a new OUT_JSON
// path for a rebuild.
const solc=require('solc'),fs=require('fs'),path=require('path');
const force=process.argv.includes('--force'), args=process.argv.slice(2).filter(a=>a!=='--force');
const base=args[0]||'contracts', outp=args[1]||'scripts/contracts_artifact_v3.json';
// refuse to replace an existing build unless --force is given
if(fs.existsSync(outp)&&!force){console.error('ERROR: '+path.resolve(outp)+' already exists; refusing to overwrite (use --force, or a new output path)');process.exit(1)}
const files={ComponentRegistry:true,GovernanceEngine:false,ComplianceCertificate:false,GovernanceEngineV2:false,GovernanceEngineV3:false};
const art={compiler:solc.version(),evmVersion:'berlin',optimizer_runs:200,contracts:{}};
for(const [f,via] of Object.entries(files)){
 const i={language:'Solidity',sources:{[f+'.sol']:{content:fs.readFileSync(path.join(base,f+'.sol'),'utf8')}},settings:{optimizer:{enabled:true,runs:200},evmVersion:'berlin',viaIR:via,outputSelection:{'*':{'*':['abi','evm.bytecode.object','evm.deployedBytecode.object']}}}};
 const o=JSON.parse(solc.compile(JSON.stringify(i)));
 const errs=(o.errors||[]).filter(e=>e.severity=='error'); if(errs.length){errs.forEach(e=>console.log(e.formattedMessage));process.exit(1)}
 (o.errors||[]).filter(e=>e.severity!='error').forEach(e=>console.log('warning',f,e.message));
 const c=o.contracts[f+'.sol'][f];art.contracts[f]={abi:c.abi,bytecode:'0x'+c.evm.bytecode.object,viaIR:via,deployed_size_bytes:c.evm.deployedBytecode.object.length/2};
 console.log(f,'viaIR',via,art.contracts[f].deployed_size_bytes,'bytes');}
fs.mkdirSync(path.dirname(path.resolve(outp)),{recursive:true});
fs.writeFileSync(outp,JSON.stringify(art));
