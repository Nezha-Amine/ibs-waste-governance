const solc=require('solc'),fs=require('fs');
const files={ComponentRegistry:true,GovernanceEngine:false,ComplianceCertificate:false,GovernanceEngineV2:false}; // viaIR per original deploy scripts
const art={compiler:solc.version(),evmVersion:'berlin',optimizer_runs:200,contracts:{}};
for(const [f,via] of Object.entries(files)){
 const i={language:'Solidity',sources:{[f+'.sol']:{content:fs.readFileSync('contracts/'+f+'.sol','utf8')}},settings:{optimizer:{enabled:true,runs:200},evmVersion:'berlin',viaIR:via,outputSelection:{'*':{'*':['abi','evm.bytecode.object','evm.deployedBytecode.object']}}}};
 const o=JSON.parse(solc.compile(JSON.stringify(i)));(o.errors||[]).filter(e=>e.severity=='error').forEach(e=>{console.log(e.formattedMessage);process.exit(1)});
 const c=o.contracts[f+'.sol'][f];art.contracts[f]={abi:c.abi,bytecode:'0x'+c.evm.bytecode.object,viaIR:via,deployed_size_bytes:c.evm.deployedBytecode.object.length/2};
 console.log(f,'viaIR',via,art.contracts[f].deployed_size_bytes,'bytes');}
fs.writeFileSync('contracts_artifact.json',JSON.stringify(art));
