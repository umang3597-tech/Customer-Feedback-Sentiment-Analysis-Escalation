// Separate Umang aggregate bridge: set PULSE_BRIDGE_KEY, SHEET_ID, REPORT_EMAIL.
function doPost(e) {
  var p=PropertiesService.getScriptProperties();var d=JSON.parse(e.postData.contents);
  if (!p.getProperty('PULSE_BRIDGE_KEY') || d.key !== p.getProperty('PULSE_BRIDGE_KEY')) return ContentService.createTextOutput(JSON.stringify({ok:false}));
  var ss=SpreadsheetApp.openById(p.getProperty('SHEET_ID'));
  var sh=ss.getSheetByName('Feedback Summary') || ss.insertSheet('Feedback Summary');
  if (!sh.getLastRow()) sh.appendRow(['Riga time','Predicted sentiment','Total cases']);
  var rows=(d.summary||[]).filter(function(x){return ['Positive','Negative'].indexOf(x.sentiment)>=0 && Number.isInteger(x.total) && x.total>=0;});
  var t=Utilities.formatDate(new Date(),'Europe/Riga','yyyy-MM-dd HH:mm');
  rows.forEach(function(x){sh.appendRow([t,x.sentiment,x.total]);});
  var email=p.getProperty('REPORT_EMAIL');if (email) MailApp.sendEmail(email,'SupportPulse feedback summary',rows.map(function(x){return x.sentiment+': '+x.total;}).join('\n'));
  return ContentService.createTextOutput(JSON.stringify({ok:true,status:'sent',rows:rows.length})).setMimeType(ContentService.MimeType.JSON);
}
